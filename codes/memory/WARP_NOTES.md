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
