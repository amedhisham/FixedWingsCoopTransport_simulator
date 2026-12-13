# Warp notes: concepts and performance lessons

What we learnt about NVIDIA Warp while writing the simulator, recorded because it comes back again and again.
Started 2026-11-30 (Warp 1.19.0, GTX 1650). Decisions about the simulator itself are in `PROJECT_PLAN.md` (§7.1 for
the parked performance/scaling items) and the model in `SIM_MODEL_NOTES.md`.

---

## 1. Arrays

- **Layout rule: batch dimensions first, vector last.** A numpy array of shape (N, 3) float32 becomes a Warp array of
  shape (N,) with `dtype=wp.vec3`: same bytes in the same order (x0 y0 z0 x1 y1 z1 ...), so it's a straight copy.
  Several batch dimensions work the same way: numpy (n_envs, n_aircraft, 3) → Warp 2-D array of vec3, indexed
  `p[env, i]`. Matrices: numpy (N, 3, 3) → array of `wp.mat33`.
- **Trap:** a (3, N) array (all x's, then all y's, ...) is not a list of vec3s. Warp usually rejects it, but if N = 3
  the shape is (3, 3) and it is accepted and silently misread. Also keep numpy arrays contiguous (no `.T` or strided
  views) before converting.
- **`wp.array(data, dtype=...)`** wraps/copies data that already exists, so it infers the shape from the data.
  **`wp.zeros(shape, dtype=...)`** / `wp.empty` / `wp.ones` create fresh memory, so you give the shape, counted in
  elements (vec3s), not floats. Same pattern as `np.array` vs `np.zeros`. For big buffers use `wp.zeros`/`wp.empty`:
  nothing is built on the CPU.
- **Views:** `p_hist[0]` on a 2-D array is a 1-D view of row 0, no copy. `wp.copy(dest, src)` copies GPU→GPU.
- **float32 by default** (`wp.vec3` = 3 × float32). Build numpy inputs as float32 so nothing is converted.

## 2. Kernels

- `@wp.kernel` functions are compiled to C++/CUDA at the **first launch** (not at definition), then cached on disk
  (`WARP_CACHE_PATH`, on D:). Typos inside a kernel only show up at the first launch.
- Defined at the top level of a file. Only a subset of Python works inside (arithmetic, `if`, `for`, Warp math and
  types; `wp.printf` instead of `print`).
- **Type annotations are mandatory**: `wp.array(dtype=wp.vec3)`, `wp.array2d(dtype=wp.vec3)`, `int` (int32),
  `float` (float32). `wp.launch` checks the arguments against them.
- Pylance flags `wp.array(dtype=...)` annotations with `reportInvalidTypeForm` ("Call expression not allowed in type
  expression"). Harmless; left as is.
- **No return value.** Outputs are written into arrays passed in.
- **Semantics, as in C++:** an array argument is a small struct holding a pointer, so writes `p[i] = ...` reach the
  original GPU memory. Scalars are copied (no by-reference scalars; use a 1-element array to get a number out).
  `vec3`/`mat33` are value types: `p_k = p[i]` is a local copy, and changing it does not change `p[i]` until written
  back. Pattern: read → compute on locals → write back.
- `i = wp.tid()`: thread index, 0…dim−1. **The launch replaces the loop over aircraft.** Threads run in no
  guaranteed order; each thread only writes its own index → no race conditions.
- Pass everything the kernel needs as arguments, not Python globals.

## 3. Launching, asynchrony, and getting data out

- `wp.launch(kernel, dim=N, inputs=[...], device=...)`: inputs in the same order as the signature.
- **Launches are asynchronous**: the call queues the kernel and returns. The time loop runs on the CPU (steps are
  sequential); the parallelism is across aircraft inside each launch.
- **A GPU→CPU copy (`.numpy()`, `print(array)`) forces a synchronisation**: the CPU waits for all queued work, then
  the pipeline restarts empty. The cost is mostly the sync, not the bytes. Never inside the time loop.
- `wp.synchronize_device(device)` before timing anything, otherwise you measure queuing, not running.
- **Seeing what's going on:** (1) history buffers on the GPU, copied once at the end (subset of envs and/or every
  m-th step for large N; counts toward the memory budget); (2) summaries computed on the GPU (max α, min tension, NaN
  flags) and only a few numbers copied back; (3) occasional copies every M steps for live monitoring; (4) for
  debugging only: small N, `device="cpu"`, `wp.printf`, Warp debug mode (bounds checking).

## 4. Performance: launch-bound vs memory-bound

Measured numbers are in `PROJECT_PLAN.md` §7.1 ("Launch overhead vs. GPU work"). The lessons:

- Time per step ≈ **max(launch overhead, GPU time)**. Launch overhead (Python + Warp packing arguments) was
  ~23 µs per launch on the laptop in performance mode (~5× worse in power-saving mode), independent of N.
- **GPU time grows linearly with N** and, for light per-thread math, is set by **memory bandwidth**, not by the
  number of cores: each thread reads and writes its state in VRAM (48 B for p, v), and the arithmetic is negligible.
  Measured ~170 GB/s of the 1650's 192 GB/s peak.
- Below the crossover (N ≈ 10⁵ for the trivial kernel, smaller for real kernels) the GPU work hides under the
  launch overhead and the GPU sits idle: **launch-bound**. Above it: **memory-bound**.
- **Fill the GPU.** Cost per aircraft-step was ~6 µs at N = 4 and ~0.0003 µs at N = 10⁷ (~20,000× cheaper).
- **Avoid VRAM round trips between kernels.** Splitting the step into one kernel per module writes intermediates
  (air data, forces) to VRAM and reads them back; a fused kernel keeps them in registers.
- Remedies (decide once the real kernels exist): CUDA graph capture, one fused kernel per step, several substeps per
  launch.
- **Hardware-specific:** cluster CPUs and GPUs move all of this. Re-measure there and tune.

## 5. Code structure: `@wp.func` (inlined device functions)

- A normal call jumps to the function and back; the compiler optimises each function on its own and can't see
  across the boundary. An **inline** function is pasted into the caller by the compiler, then the combined code is
  optimised as one piece (values stay in registers, repeated or unused work removed). The function exists in the
  source, not in the compiled program.
- Warp compiles `@wp.func` functions so the compiler inlines them, practically always.
- **Modular source, monolithic execution:** each module of `SIM_MODEL_NOTES.md` becomes a `@wp.func`, traceable to
  its equations and testable on its own with a tiny test kernel; kernels are thin wrappers that chain them. Fusing
  modules or adding substeps changes only the wrapper, never the physics.
- Introduced when stage 3 (aerodynamics) arrives; not needed for the stage 1 kernel.

## 6. Environment

- Caches kept off the small home partition: `WARP_CACHE_PATH`, `CUDA_CACHE_PATH`, `UV_CACHE_DIR` (see
  `PROJECT_PLAN.md` §9.2).
- The first launch of a new or edited kernel prints "Module ... load ... (compiled)" and takes ~0.5–2 s; later runs
  load from the cache.
- **Driver/library mismatch** (2026-12-02): an automatic Ubuntu update replaced the NVIDIA driver libraries while the
  old kernel module was still loaded. Symptoms: `nvidia-smi` "Driver/library version mismatch", Warp "CUDA driver not
  available" and `Invalid device identifier: cuda:0`. Fix: reboot. (Optional: hold the `nvidia-*-580` packages to
  upgrade on purpose.)

## 7. Patterns and gotchas met while building Modules 1–3 (2026-12-01/02)

- **Package layout:** `codes/sim/` is a package (empty `__init__.py`); inside it use relative imports
  (`from .air_data import air_data`); the script `codes/main.py` uses absolute ones (`from sim.carrier_kernel import carrier_step`).
  `@wp.func`s from other files work in kernels (Warp compiles each file as its own module and links them). No
  `wp.init()` in package files.
- **`@wp.func` can return several values** (`a, b = f(x)`), all value types. Arguments are single values (`vec3`,
  `mat33`, `float`, structs), not arrays: the kernel picks out `[e, j]` and passes them in.
- **Inside a kernel, define a variable before an `if` and override it inside** (e.g. Taylor default, closed form in
  `if theta >= 1e-2:`). A variable that exists in only one branch causes trouble.
- **Matrices are indexed by rows:** `R[0]` is the first row. For columns, transpose first (`wp.transpose(R)[0]`).
  Build from columns with `wp.matrix_from_cols(c, s, n)`. `wp.skew(phi)` gives [φ]×; `wp.identity(n=3, dtype=float)`.
- **`mat33` and structs can be kernel arguments by value** (e.g. `I_B: wp.mat33`), built on the host with
  `wp.mat33(numpy_3x3_float32)` (row by row).
- **`@wp.struct`:** a fixed bundle of named floats, passed as one argument (`c.Cm_q` inside). Fill on the host with
  `c = MyStruct(); setattr(c, name, value)`; `MyStruct.vars` lists the field names. Our `coeffs_from_dict` fills every
  field by name and raises `KeyError` if one is missing.
- **float32 `exp` overflows to `inf` (no error) above ~e^88**, and inf/inf = NaN. Rearrange formulas so overflow ends
  in const/inf = 0 (the σ rewrite, `SIM_MODEL_NOTES.md` §3.6). Likewise avoid 1 − cos θ for small θ (cancellation;
  use 2 sin²(θ/2)) and √(1 − x²) (can go negative by round-off; use a sum of squares).
- **Pylance warning** "Call expression not allowed in type expression" on `wp.array(dtype=...)` annotations: harmless.
- **A kernel's argument list must match the launch `inputs` order**; same-type arguments swapped (e.g. `T_min`,
  `T_max`) are not caught. Keep the grouping: state, inputs, recording, diagnostics, scalars, constants.
- **ρ = 0 is a cheap regression knob:** it zeroes all aerodynamic forces and torques, so any new aero wiring must
  reproduce the no-air results bit for bit.

**Added 2026-12-12/13 (load and cables):**
- **Kernel or function?** A `@wp.func` only runs inside a kernel; a kernel is what Python launches. Separate kernels are needed when
  something from Python must run in between (Newton's solver), when the number of repetitions differs (once per step vs per
  substep), or when one thread needs the finished results of several others (the load needs all 4 cable forces: a second
  kernel starts only after the first has finished).
- **What an extra launch costs** (stand-in kernel ≈ 31–56 µs + load kernel, GTX 1650): ≈ 0.5 µs up to 512 environments, ≈ 6 µs at
  4096. The CPU prepares the next launch while the GPU is still busy, so the overhead is hidden; it only shows when the GPU
  has nothing to do (Newton's `collide()`, §8). CUDA graphs did not change this case.
- **Structs can hold arrays:** `@wp.struct` with `wp.array` fields = one kernel argument; writing `L.p[e] = ...` changes the
  real array. Used for `Load` and `Cables`.
- **CUDA graphs:** run once before capturing (compiles, allocates); captured argument VALUES are frozen, array contents are not;
  so the step index k stays outside the cable graph (`correct_velocities` is launched separately).
- **float32 drift:** adding a small, constant v·Δt to a large position rounds the same way every step: 117 mm in 20 s at
  z ≈ 1000 m, v_z = 6 m/s.
- **Rerun replay:** "Failed to find Rerun Viewer executable in PATH" appears when the venv's python is called directly without
  activating the venv.

## 8. Optimisation (parked; revisit when profiling the full simulator)

Measured 2026-12-10 on the laptop (GTX 1650, 4 GB), `codes/benchmarks/time_collisions.py`: 4 aircraft per
environment, level flight far apart (no contacts, so the narrow phase does almost no work), 500 steps.

| N_env | build [s] | step only [ms/step] | + collisions [ms/step] |
|---|---|---|---|
| 1 | 0.15 | 0.069 | 0.84 |
| 64 | 0.93 | 0.076 | 1.13 |
| 512 | 7.1 | 0.133 | 1.20 |
| 4096 | 53 | 0.439 | 1.02 |

Collision check = 7 launches per step (ours: `sync_poses_kernel`, `crash_kernel`; Newton's `collide()`: bounding
boxes, broad phase, 2 × narrow phase, buffer check). `collide()` alone takes ≈ 0.54 ms of CPU time per call with the
GPU idle: launch-bound (§4). The overhead is paid **every step** (total grows with n_steps; the fraction stays the
same), shared by all environments of that step.

Candidates, in order of value:
1. **CUDA graph capture (highest).** Record one whole step (our `carrier_step`, sync, `collide`, crash kernel, later the
   cable solver) once, replay it as one launch: removes most of the per-step launch overhead, which keeps paying in
   long back-to-back RL episodes. Needed first: `carrier_step` takes `k` as a plain argument, and a recorded graph freezes
   argument values, so `k` must move into a GPU array.
2. **Build time: `replicate`.** `build_collision_model` adds every body and box in a Python loop (53 s at 4096
   environments, once per run). Build one world and let Newton copy it N times.
3. **Memory (parked until the real inputs are known: cluster GPU, episode length, RL buffer).** Contact buffer:
   Newton's default 560 slots per environment × 96 B (≈ 220 MB at 4096 environments); settable with
   `CollisionPipeline(rigid_contact_max=...)`, but a full buffer drops contacts (could hide a crash), so not capped
   for now. The larger item is our histories: ≈ 1.8 MB per step at 4096 environments (≈ 10.8 GB for a 60 s
   episode); for RL keep only what the RL buffer needs and record full histories for a few environments.
4. `air_data` called twice per step (PROJECT_PLAN §7.1, optimisation candidates).
