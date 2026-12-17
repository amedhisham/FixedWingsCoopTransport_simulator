# Part 0: Simulator architecture and shared blocks (decided 2026-12-01)

## 0.1 Architecture

- **One fused Warp kernel per time step** (`carrier_step` in `codes/sim/carrier_kernel.py`), one thread per **environment**,
  looping over its aircraft (§0.3). Each module (and each shared block such as air data) is a `@wp.func`, an inlined
  device function traceable to its equations here and testable on its own; the kernel chains them. (Why: launch
  overhead and memory bandwidth, see `PROJECT_PLAN.md` §7.1 and `WARP_NOTES.md` §4–5.)
- **Modules return derivatives; only the kernel integrates.** `translational_dynamics` returns (ṗ, v̇),
  `rotational_dynamics` returns ω̇; the kernel integrates. Since 2026-12-07: RK4 (p, v, ω) and RK4 on φ for R
  (§2.6), via `derivatives` called at 4 stages; before that explicit Euler / Lie–Euler.
- **Constants** are kernel arguments (scalars, `mat33`, `vec3`) or `@wp.struct`s (`MomentCoeffs`, `ForceCoeffs` in
  `codes/sim/params.py`, filled from the printed FRD numbers by `coeffs_from_dict`).
- **Current per-aircraft order in the kernel (2026-12-02):** read state k (p, v, R, ω) → `air_data` (+ low-airspeed
  flag) → clamp u to ±δ_max → `aero_torque` (Module 1) and `aero_force` (Module 3 aero), both from the same air data
  and u_sat → `translational_dynamics`, `rotational_dynamics` → p, v, ω by explicit Euler, R by
  orthonormalise(R_k exp(Δt[ω_k]×)) → write state k+1 and histories.
  **Since 2026-12-07 (RK4, §2.6):** clamp u once → 4 stages, each `derivatives` (air data → aero torque and force
  → ṗ, v̇, ω̇) at the stage state + `phi_dot` → weighted averages → write state k+1 and histories. T, u, f_ext, w
  are held constant over the step.
- **Modules exchange data through value types, not `wp.array`s.** Within a step, results pass from one module to
  the next as function arguments and return values (`float`, `wp.vec3`, `wp.mat33`), which live in registers.
  E.g. τ_aero^B goes from Module 1 to Module 2 as a returned `vec3`, never written to a GPU array and read back.
- **`wp.array`s (GPU memory buffers, allocated from Python) are used only for:**
  - **state** that carries over between steps: p, v, R, ω;
  - **inputs** from outside the kernel: T, u, f_ext, w (and per-aircraft constants if ever needed);
  - **logging and diagnostics** we choose to keep: histories, flags, and intermediates such as α, β only if we want
    to record them.
- **Euler timing rule** (with RK4: the same rule per stage, every module uses the stage state): every module evaluates its derivatives from the state at step k (p_k, v_k, R_k, ω_k).
  Shared quantities (air data) are computed once at the start of the step from that state, never carried over from
  the previous step's partial updates (e.g. v_{k+1} with R_k would be a state that never existed).

## 0.2 Shared block: air data

(paper eqs. 4, 5, 6, 8, 9; used by Module 1 and Module 3. Previously listed inside Module 1, §1.4.)

**Inputs:** v_k^W, R_k (state), w_k^W (environment, per aircraft, zero for now), ρ, ε (constants).

**Equations, in order:**

1. v_a^B = Rᵀ (v^W − w^W)   (eqs. 4–5 combined: rotate the air-relative velocity, then normalise once)
2. V_a = ‖v_a^B‖   (true airspeed, unfloored; used for the flag and for logging)
3. ‖v_a‖_ε = max(V_a, ε),  ẽ_a^B = v_a^B / ‖v_a‖_ε,  q̄ = ½ ρ ‖v_a‖_ε²   (regularisation, paper after eq. 6; equal
   to the unregularised e_a^B and q = ½ρV_a² (eq. 6) whenever V_a ≥ ε)
4. α = atan2(−v_{a,z}^B, v_{a,x}^B)   (eq. 8)
5. β = atan2(−v_{a,y}^B, √((v_{a,x}^B)² + (v_{a,z}^B)²))   (eq. 9)

**Steps 4–5 are our reformulation of eqs. 8–9 (derived 2026-12-01, to check together):** in B the triad is
(c, s, n) = (e₁, e₂, e₃), so e_a·c, e_a·s, e_a·n are the components of e_a^B. atan2 depends only on the ratio of
its arguments, so multiplying both by V_a changes nothing; and for a unit e_a, √(1 − e_y²) = √(e_x² + e_z²).
Hence the forms above equal eqs. 8–9 exactly. Why use them: they don't need a unit vector (the regularised ẽ_a is
not unit when V_a < ε, which would make the paper's √(1 − e_y²) give a wrong β); a sum of squares can't go
negative through round-off (1 − e_y² can, giving NaN); and atan2(0, 0) = 0 in Warp, so V_a = 0 gives no NaN.

**Outputs (value types, to Modules 1 and 3):** V_a, ẽ_a^B, α, β, q̄. (ẽ_a^B is currently unused: with B&M's force
directions, §3.6, the force needs only α and β. It is kept for the paper's eq. 7 form and for logging.)

**Diagnostic:** if V_a < ε, a per-aircraft `low_airspeed` flag (int array) is set to 1 and never reset (sticky).
After the run, Python reports flagged aircraft with `warnings.warn`, without interrupting the run. It should never
trigger in normal flight.

**Constants:** ρ = 1.2682 kg/m³ (Aerosonde sets; paper Sec. V uses ISA 1.225). ε = 1.0 m/s, **placeholder**: the
paper gives no value; must be far below the stall speed of the chosen airframe (`PROJECT_PLAN.md` §7.1).

**Sign conventions of α and β vs. B&M (derived 2026-12-01, accepted):** B&M define α = atan(w_r/u_r) and
β = arcsin(v_r/V_a) with FRD body components (u_r forward, v_r right, w_r down). In FLU, v_r = −V_a (e_a·s) and
w_r = −V_a (e_a·n), which gives exactly eqs. 8 and 9. So **α and β mean the same in the paper and in B&M**
(positive α = nose above the airflow; positive β = moving to the right). They are defined by formula from the flow,
not as rotations about an axis, so they don't depend on axis directions. The FRD→FLU sign flips live in the
coefficients (C_m, C_n, …), the rates (q, r) and I_xz, not in α and β (Part C, C.4 issue 5).

**Implementation:** `air_data(v_W, w_W, R, rho, eps)` in `codes/sim/air_data.py`, called once per aircraft at the
top of the loop in the step kernel (`codes/sim/carrier_kernel.py`). Tested 2026-12-01: (20, 0, −2) m/s gives α = +5.71°; (20, 3, 0) gives β = −8.53°; V_a = 0 gives no NaN
and sets the flag.

**Warp check:** no red flags. One mat33ᵀ·vec3, a length, a max, two atan2 and one sqrt per aircraft; no arrays inside.

## 0.3 Environment structure: N environments × n aircraft (decided 2026-12-01)

- **N independent environments** run in parallel (the scale: thousands). **Each environment = n aircraft (3–6) + one
  load**, coupled through n cables.
- **Two kinds of work per step:**
  - per-aircraft: air data, Modules 1–3, the cable force on that aircraft. Depends on that aircraft and its
    environment's load; naturally parallel over N × n.
  - per-environment: the load's dynamics (sum of the n cable forces, integration). Depends on all n aircraft;
    naturally parallel over N.
- **Data layout** (batch dimensions first, `WARP_NOTES.md` §1): aircraft quantities are 2-D arrays of shape (N, n),
  indexed `[env, j]`; load quantities are 1-D arrays of shape (N,). The current single-aircraft code is the special
  case of 1-D arrays.
- **Threading, first choice: one thread per environment (launch `dim=N`), looping over its n aircraft.**
  n is read from the array shape (`p.shape[1]`), not passed separately. Per step:
  1. for j = 0…n−1, all from the state at step k: air data, aerodynamics, (later) the cable force between aircraft j
     and the load, added to a running sum of forces on the load; then integrate aircraft j and **write its state
     k+1 immediately**;
  2. after the loop: (later) integrate the load with the summed cable forces and write its state k+1.

  Why aircraft j can be written inside the loop: its cable force depends only on its own state and the load's state
  at step k; aircraft never read each other's state, and the load is updated only after the loop. So the Euler timing
  rule holds. (An earlier three-pass version, compute all forces, then the load, then integrate all aircraft, would
  have had to keep n intermediate results between passes; Warp has no variable-size local storage in a kernel, and
  the one-pass version needs only one running sum.)

  Why per environment: the coupling is a plain loop in one thread (no synchronisation between threads); still one
  fused kernel per step with intermediates in registers; and the per-aircraft `@wp.func`s are unchanged, since they
  act on one aircraft's value types whoever calls them. Without a load, the n aircraft simply don't interact.
  **Update 2026-12-12:** the load has its own kernel `load_step` (one thread per environment, §0.7) instead of step 2
  above: the cable forces now come from Newton and are fixed over the step, so there is no running sum to share.
- **Layout test (free):** while aircraft don't interact, the same aircraft run as 1 environment with n aircraft and as
  n environments with 1 aircraft must give bit-for-bit identical results; any difference is an indexing bug.
- **Trade-off, open (decide by measurement once the real kernels exist):** parallelism is N, not N × n. For small N
  (e.g. 1000 environments) the GPU is under-filled and launch-bound (`PROJECT_PLAN.md` §7.1). Alternative: one
  thread per aircraft (an (N, n) launch) for the per-aircraft physics, plus a per-environment step for the load
  (a second launch with cable forces passed through arrays, or Warp's block-level/tile features to share data
  between the threads of one environment). The physics functions are the same either way.
- **Constraint:** arrays are rectangular, so n is fixed within a batch. Mixed fleets (different n per environment)
  would need padding to the largest n plus a mask for unused slots.
- **Consequence for the modules being written now:** every module stays a pure `@wp.func` on one aircraft's value
  types. The arrays become (N, n) and the kernel becomes per-environment when the cable and load arrive (build
  stage 2 in `PROJECT_PLAN.md` §5.1: n aircraft + point-mass load).

## 0.4 Collision detection (decided 2026-12-08; implemented 2026-12-10; ground crash test passes)

**Update (2026-12-14):** load and cables are in the check too; `crash_reason` is now the number of the object hit (−1 = ground),
not a reason code; `air_of` is now `obj_of`; dt = 0.002 s. Details: `CABLE_SIMULATION_NOTES.md` §12e-bis. The text below is
the aircraft-only state.

**Status (2026-12-10):** code in `codes/sim/collisions.py` (`build_collision_model`, `sync_poses_kernel`,
`record_contact`, `crash_kernel`), freeze block in `carrier_step` (`sim/carrier_kernel.py`, new arg `done` after `low_airspeed`),
`AIRCRAFT_PARTS` in `sim/params.py` (meshes.py and main.py import it), wiring in `main.py` (`check_collisions(k_state)`
before the loop with 0 and after each step with k + 1; end-of-run summary). Design gone through again with the user
2026-12-10 (timing = state index k_state; one thread per contact slot applied to each aircraft involved; skip test).
**Skip test:** a contact is ignored iff its environment crashed at an EARLIER check, `0 ≤ env_crash_step[e] < k_state`.
Not `done[e] == 1` alone: a thread of the crash check itself may already see `done = 1` written by another thread
and would then drop its own aircraft's crash record. Not `done` combined with `env_crash_step` either: GPU threads do
not guarantee the order in which another thread's writes become visible (`done = 1` could be seen before
`env_crash_step = k_state`); `env_crash_step` alone reads either −1 or k_state during the crash check, both "carry on".
`done` is read only by the `carrier_step` and `load_step` kernels.
**Ground crash test passes (2026-12-10):** test C (glide, T = 0, start speeds 20–40 m/s) from z = 100 m, 1 env × 4
aircraft: aircraft 0 (20 m/s start, phugoid dive) detected as ground crash at state 728; its lowest box corner was at
z = 0.154 m at state 727 (near miss, no crash) and −0.005 m at state 728 (first state with d ≤ d_crash); environment
frozen from there (p constant, v and diagnostics NaN). The other 3 aircraft stop too (same environment).
**⚠ Open before close-formation runs:** aircraft–aircraft crash detection is NOT tested yet, and the tunnelling
limitation (point 4) is not fixed. Both deferred until aircraft fly close (PROJECT_PLAN §8.0 item 2b).
Crash markings in the plots done 2026-12-10 (`plotting.mark_crash`; point 1). collide() runtime measured 2026-12-10
(point 6). §3.5 code layout updated 2026-12-10.
Prototype check (2026-12-08): Newton + our d formula gave exactly −0.0100 and +0.0900 m for known poses; 4 contacts per
box resting on the plane.

**1. Goal and decision (2026-12-08).** Detect collisions; do not simulate contact physics. When a body touches the
ground or another body, the simulator flags it and **ends that environment**: `crashed[e, j]` (which aircraft), the
crash time, `done[e] = 1`, a reason code. From the next step the environment is frozen (not integrated; its histories
keep the frozen state); other environments continue. Resetting a done environment is up to whoever drives the
episodes (RL or a test script); the simulator only reports. Not handled on the RL side.
Histories after a crash: the pose (p, R) stays frozen (the wreck stays visible where it crashed); v, ω and the
per-step diagnostics (v̇, ω̇, α, β, V_a) are NaN (not defined after a crash), so plots stop at the crash. The live state
arrays keep their last values. **Plots must make the crash unmistakable** (a frozen p alone could be misread): red
dashed line at the crash time in every panel, red shading after it, the reason in the label, a red ✕ at the crash
point in the 3D trajectory. Parked (visualization): the crashed aircraft turns red in the replay.

**2. Architecture: Newton as a collision detector.** Newton's `CollisionPipeline` (newton 1.8.0) is used for
detection only; its solvers are not used for the aircraft.
- Built once before the run (a Newton `Model`): one **kinematic** body per aircraft (`add_body(is_kinematic=True)`:
  Newton never moves it, we set its pose), with collision shapes (point 3); one Newton **world** per environment
  (`begin_world` / `end_world`), so bodies in different environments are never checked against each other; a
  **ground plane** at z = 0 added outside all worlds (shared, checked against every world). Kinematic–static and
  kinematic–kinematic pairs are checked (`include_static_kinematic_pairs`, default on).
- Per step, in order:
  1. our `carrier_step` kernel (RK4) → p, R; frozen environments skipped;
  2. sync kernel → Newton `state.body_q` = (p, quat(R)) for each aircraft body;
  3. `pipeline.collide(state, contacts)` → contacts (touching or near shape pairs);
  4. our crash kernel → separation d per contact (point 4); d ≤ 0 → `crashed`, `done`, reason.
- Later (agenda 2c, item 6): the **load** gets its own dynamics in our kernel (like the aircraft) and enters Newton
  as another kinematic body with a collision shape. Only the **cable** is simulated by a Newton solver, attached at
  both ends to bodies we move (aircraft and load); it returns the cable tensions, fed back to the aircraft and the
  load as external forces. Coupling details: agenda item 6 (professor's document pending).

**3. Collision geometry.** Each aircraft body carries the **same 4 boxes as the visual mesh** (`AIRCRAFT_PARTS` in
`codes/visualization/meshes.py`: fuselage, wing, horizontal tail, vertical tail; centres and half-extents in body FLU
axes), added with `add_shape_box`. One source for visual and collision geometry. Shapes on the same body are not
checked against each other. One box around the whole aircraft was rejected: it fills the space between wing and tail
and would give false collisions in close formation.
⚠ The fuselage and tail sizes are rough; only span and chord come from the Aerosonde. Two follow-ups (later):
- **Tolerance:** a crash should not hinge on exact tail sizes. Use a safety distance in the crash criterion (point 4),
  so "too close" already counts as a crash.
- **Geometry from the airframe:** derive the boxes from the airframe dict (span b, chord c̄, plus fuselage and tail
  dimensions added to the dict), so that changing airframe changes the collision and visual shapes together.

**4. Crash criterion: two thresholds.** For each contact Newton reports, the signed separation (Newton's own
`contact_surface_separation`, `newton/_src/sim/contacts.py`, also used by its XPBD solver):

  x₀ = X_b0 · p₀,   x₁ = X_b1 · p₁   (contact points from body frame to world, with the body poses X)

  **d = n · (x₁ − x₀) − (m₀ + m₁)**

n: unit contact normal from shape 0 to shape 1; m₀, m₁: shape margins (0 for us). d > 0 is a gap, d < 0 is
penetration.

```
d:  penetration ← 0 ──── d_crash ──────── d_warn ────→ far apart
                  └ crash ┘└── near miss ──┘   (nothing reported beyond d_warn)
                  freeze      record only
```

- **d_warn = 0.2 m = Newton's detection gap** (set as the shapes' `gap`): pairs closer than this are reported,
  farther pairs are not. One parameter, so Newton's gap and our warning threshold cannot disagree.
- **d_crash < d ≤ d_warn: near miss.** No message during the run: the kernel records it in
  `near_miss_hist[k, e, j]` (smallest d of aircraft j at step k; +∞ if none). The step index is the timestamp
  (t = k Δt), so near misses can be reviewed, summarised and plotted after the run. The simulation continues.
- **d ≤ d_crash = 0.1 m: crash.** `crashed[e, j]`, crash time, `done[e] = 1`, reason; the environment freezes
  (point 1). A crash already counts before actual contact: the tolerance from point 3.
- Must hold: d_crash < d_warn.
- **Reason codes:** 1 = ground (one shape has no body: the ground plane), 2 = aircraft–aircraft. Reserved for later:
  load–ground, cable, etc.
- **Why the signed d and not the distance ‖x₁ − x₀‖:** the norm is ≥ 0 and cannot tell apart from overlapping
  (5 cm above the ground and 5 cm sunk in both give 0.05; 30 cm sunk in gives 0.30 > d_warn, i.e. no crash). The
  sign matters because we only check once per step: at ≈ 34 m/s an aircraft moves ≈ 0.34 m per step (> d_warn), so
  it can go from "not reported" to "already overlapping" in one step; any negative d is still ≤ d_crash.
- **Who does what:** `collide()` (Newton) does the geometry only: broad phase (bounding boxes inflated by the gap,
  different worlds and same-body shapes never paired) then narrow phase (closest surface points; a contact is written
  if within the gap or overlapping: shapes, points in body frames, normal, margins). It knows nothing about crashes,
  environments or our thresholds. The crash kernel (ours) computes d from those ingredients (Newton stores them for
  its solvers, which compute d themselves; we use no solver, so we compute it), maps shape → body → (e, j), applies
  the two thresholds and writes the records.
- **Edge case (accepted 2026-12-10):** if, in the same check, one aircraft is below d_crash from both the ground and
  another aircraft, parallel threads write its `crash_reason` and the last write wins, so the stored reason is either
  one. Rare; the environment ends either way. (Different aircraft write different cells, so crashes of several
  aircraft in the same check are all recorded.)
- ⚠ **Known limitation: tunnelling between checks.** Checks are discrete (once per step). Ground: sink rate at the
  glide angle ≈ 6 m/s → ≈ 0.06 m per step, caught. Aircraft–aircraft: head-on closing speed ≈ 70 m/s → ≈ 0.7 m per
  step, more than the wing box (0.02 m thick) or fuselage (0.12 m); two aircraft can be apart at one check and past
  each other at the next, never seen. Fix later (discuss when formation flight starts): swept check of the motion
  between two checks, or shapes inflated by about the distance moved per step.

**5. Mapping a contact back to (e, j).** Contacts come as shape indices (`rigid_contact_shape0/1`). `model.shape_body`
gives each shape's body (−1 for the ground plane). The model is built in our own loop (for e: `begin_world`; for j:
`b = add_body(...)`; `end_world`), recording each body index as it is created: `body_of[e, j] = b`, and the inverse
tables `env_of[b]`, `air_of[b]`. So a contact maps to (e, j) through our own tables, without relying on Newton's
internal ordering. An aircraft–aircraft contact marks both aircraft.

**6. Runtime rule.** `collide` runs every step on top of our kernel. Measure its cost against the step kernel alone
(agenda 2d). If Newton is too slow, we write our own detection (design to be discussed then).
**Measured 2026-12-10:** ≈ +1 ms per step, launch-bound (CPU queuing of 7 small launches), roughly independent of
N_env; own detection would be launch-bound the same way. Decision: keep Newton's `collide()`. Numbers and parked
optimisations (CUDA graphs first): `WARP_NOTES.md` §8.

**7. Later.** The load (own dynamics in our kernel) and the cable (Newton solver) join the same Newton model
(point 2): the load as a kinematic body with a collision shape (reason code load–ground), the cable through its nodes
(cable–ground, cable–aircraft, cable–cable tangling). The near-miss record (`near_miss_hist`) can later serve safety
metrics or RL rewards.

## 0.5 Tether: first sizing of the cable length (rough estimate, discussed 2026-12-10)

**Purpose.** A reasonable cable length L for the first Newton cable experiments, not an optimal design. The full
sizing is a coupled design problem (airframe, load mass, cone angle, speed, thrust, cable material) left for later;
this section keeps all the reasoning so it does not have to be worked out again. Unless marked otherwise, the
derivations below are **mine** (standard flight mechanics, not taken from a paper); the coordinated turn itself is
standard (e.g. B&M).

Symbols: m aircraft mass, S wing area, ρ air density, C_L,max maximum lift coefficient, V airspeed (= speed, no
wind), φ bank angle, r radius of the circle flown, L cable length, h height of the circle above the load, θ cable
angle from the vertical (the paper's colatitude), N number of carriers, m_load load mass, T cable tension.
**L_lift** is the lift (written so it cannot be confused with the cable length L).
Cable material (point 9): d cable diameter, A = π d²/4 cross-section, ℓ_seg segment length in Newton.
- **E, Young's modulus [Pa]:** stiffness of the material under stretching. Stress = E · strain, T/A = E · ΔL/L, so a
  cable stretches by **ΔL = T L / (E A)**, i.e. it acts as a spring of stiffness **k = EA / L** [N/m]
  (source for the stiffness relation, given by the user: TU Delft OCW, Materiaalkunde 1, chapter 5 slides,
  https://ocw.tudelft.nl/wp-content/uploads/Materiaalkunde_1_slides_chapter5.pdf). **EA [N]** is the axial stiffness.
  Per Newton segment: the n_seg joints are springs **in series**, and n equal springs k in series give k/n; for the
  chain to stretch like the whole cable, k/n_seg = EA/L, so **k = EA/ℓ_seg** (my step). Example with the sourced
  Dyneema values below: E ≈ 110 GPa, d = 3 mm → A = 7.1 mm², EA ≈ 7.8 × 10⁵ N; 100 N over 30 m stretches it ≈ 4 mm.
  **Dyneema SK78 sources (2026-12-11):** fibre modulus 110–114 GPa and tenacity 3.3–3.4 GPa (DSM Dyneema technical
  brochure, SK78-2640 / SK78-1760, https://www.dyneema.com/media/gfanjy0v/dyn338-sk80-technical-brochure-artwork-visual.pdf;
  table layout garbled in the extract, to confirm against the official SK78 datasheet); specific gravity 0.97,
  i.e. density ≈ 970 kg/m³ (supplier sheet, https://cdn1.shipserv.com/ShipServ/pages/supplierDetailId-651c40f800f6ff84c1b91849/SupplierAdditionalDocuments/67fea9759938e21a1f231604.pdf);
  3 mm 12-strand SK78 rope breaking load: Marlow D12 78 average 995 kg (≈ 9.8 kN), minimum 855 kg (≈ 8.4 kN)
  (https://shop.marlowropes.com/d12-78-3mm-white-100mr-ty0049); Gleistein DynaOne HS 11.8 kN spliced, 13.1 kN
  straight (https://www.gleistein.com/en/geo-marine-rope/dynaone-hs); LIROS D-Pro 950 daN ≈ 9.5 kN
  (https://www.liros.com/catalog/en/d-pro-3mm-p1853/).
  ⚠ These are **fibre** values; a braided **rope** is less stiff than its fibre (the strands are twisted and not
  the whole circle is fibre), so the rope's EA should eventually come from a rope datasheet (load–elongation curve),
  not fibre E × π d²/4. Fine for the experiments. E sets the cable's "spring" between aircraft
  and load, hence its fastest vibrations and the time step needed.
- **ν, Poisson's ratio [–]:** how much the material gets thinner when stretched (sideways strain / axial strain),
  typically 0.3–0.5. With E it gives the shear modulus G = E / (2(1 + ν)) [Pa], used by Newton for the shear and
  twist stiffness. Matters little for a cable that mostly pulls, but Newton's material input needs it (or G).
- Other rigidities Newton accepts directly instead of E, ν: **EI** (bending [N·m²]), **kGA** (shear [N]), **GJ**
  (twist [N·m²]).

**1. Coordinated level turn, no cable (standard).** Lift tilts with the bank; vertical balance and centripetal force:

  L_lift cos φ = m g,  L_lift sin φ = m V²/r  ⇒  **r = V² / (g tan φ)**

r ∝ V²: speed dominates. Two ways to shrink r: fly slower, bank harder. Both are limited (points 2–3).

**2. Stall in a turn.** From the vertical balance L_lift = m g / cos φ = n m g, with the **load factor n = 1/cos φ**.
The same C_L,max must give n times the lift, so the stall speed rises:

  V_s = √(2 m g / (ρ S C_L,max)),  **V_s,turn = V_s √n = V_s / √(cos φ)**

+19 % at φ = 45° (n = 1.41), +41 % at φ = 60° (n = 2). Banking costs stall margin.

**3. Why a bank limit is needed.** Flying at V = V_s,turn, r = V_s² / (g cos φ tan φ) = V_s² / (g sin φ) → V_s²/g as
φ → 90°: the stall boundary alone does not bound r (the aircraft "stands on its wing"). Real autopilots cap φ,
typically 30–45° for small UAVs (ArduPilot default roll limit 45°, from memory, not checked). Steep banks also cost
thrust (induced drag ∝ n²).

**4. Minimum radius, closed form.** Fly with a speed margin V = 1.2 V_s,turn:

  V² = 1.44 · (1/cos φ) · 2 m g / (ρ S C_L,max),  r = V² / (g tan φ)

  **r₀ = 2.88 · (m/S) / (ρ · C_L,max · sin φ)**   (2.88 = 1.2² · 2)

g cancels; size does not appear: only the **wing loading m/S** over C_L,max (and the bank limit, and the margin).
Numbers with V_s = 15.5 m/s (realistic for the X8 / Skyeye / Aerosonde class: PROJECT_PLAN §8.0 item 3):

| φ_max | n | V_s,turn | V = 1.2 V_s,turn | r₀ |
|---|---|---|---|---|
| 30° | 1.15 | 16.7 m/s | 20.0 m/s | 71 m |
| 45° | 1.41 | 18.4 m/s | 22.1 m/s | 50 m |
| 60° | 2.00 | 21.9 m/s | 26.3 m/s | 41 m |

Wing loading comparison (φ = 45°): paper's Sec. V airframe m/S = 2/0.25 = 8 kg/m² → r₀ ≈ 22–30 m; our Aerosonde
m/S = 11/0.55 = 20 kg/m² → r₀ ≈ 50 m. 2.5× the wing loading, 2.5× the circle.
**Do not use our own model's stall for this:** our B&M model stalls too late (C_L,max ≈ 2.42 at α ≈ 24°, V_s ≈
11.3 m/s; PROJECT_PLAN §8.0 item 3), so it would give a circle that is too tight. V_s from real data.

**5. The cone (Pythagoras).** The load hangs at the apex, the carriers fly the circle of radius r at height h above
the load, each cable is a slant side of the cone:

  **L² = r² + h²**,  sin θ = r/L,  cos θ = h/L

Each cable's tension splits into **T · r/L horizontal (inward)** and **T · h/L vertical (down on the aircraft)**.
Static load (load at rest at the apex, N carriers sharing equally): **N · T · h/L = m_load g**, so
T = m_load g L / (N h) = m_load g / (N cos θ).

**6. The load in the force balance.** Assumptions: steady circular orbit, load at rest below the centre, N carriers
sharing equally, straight massless cables. **Load share per aircraft μ = m_load / (N m)** (μ = 1: each aircraft
carries a load equal to its own mass). Per aircraft, the cable pulls down by μ m g and inward by μ m g tan θ:

  vertical:  L_lift cos φ = (1 + μ) m g
  horizontal: L_lift sin φ + μ m g tan θ = m V²/r

- The wing carries (1 + μ) m g: load factor (1 + μ)/cos φ, stall speed × √(1 + μ); with the same 1.2 margin
  **V² = (1 + μ) V₀²** (V₀: the no-load speed of point 4).
- Substituting: **r = r₀ · (1 + μ) tan φ / [ (1 + μ) tan φ + μ tan θ ]**, always < r₀.
- So the load **shrinks** the circle (inward pull), but only by **flying faster** (√(1 + μ)).
- Special case, zero bank (φ = 0): all centripetal force from the cable, μ m g tan θ = m V²/r (the paper's
  zero-bank result: bank → 0 when the tension balances the centrifugal force).

Aerosonde, φ = 45°, θ = 60° (r₀ = 50 m, V₀ = 22.1 m/s), N = 4:

| μ | m_load | V needed | r | L = r / sin θ |
|---|---|---|---|---|
| 0 | 0 | 22.1 m/s | 50 m | 58 m |
| 0.25 | 11 kg | 24.7 m/s | 37 m | 43 m |
| 0.5 | 22 kg | 27.1 m/s | 32 m | 37 m |
| 1.14 | 50 kg | 32.3 m/s | 26 m | 30 m |

(Correction made in the discussion: the 50 kg case does not close at a **fixed** 22 m/s, since V_s,turn rises to
≈ 22.6 m/s; it closes at ≈ 32 m/s.)
What then limits the load is no longer geometry:
- **Thrust:** induced drag ∝ (wing load)² ≈ (1 + μ)², parasite drag ∝ V². ⚠ Our T_max is a DUMMY (10⁶ N, C.4c),
  so the simulator cannot see this limit yet (agenda item 8).
- **Structure:** wing load factor (1 + μ)/cos φ ≈ 3 at μ = 1.14, φ = 45°; small UAVs are rated roughly 3–4 g
  (rough, not sourced).
- **Cable:** T = m_load g / (N cos θ) = 245 N per cable in the 50 kg case.
The design numbers: **μ = m_load/(N m), θ, and the wing loading m/S** (with φ_max and the speed margin).

**7. Why long cables are costly.**

| issue | scales with | why it matters |
|---|---|---|
| aerodynamic drag on the cable | ∝ L · d · V² | probably the largest (estimate below) |
| cable weight and sag | ∝ L | the cable is no longer straight; part of the tension holds the cable itself |
| slow dynamics | lower natural frequencies for longer L | waves along the cable, slack-then-snap events |
| strength and material | tension ∝ load, weight ∝ L | a long cable carries its own weight: thicker, heavier, more drag |
| simulation cost | number of segments ∝ L | Newton models the cable as segments (point 9) |

**Cable drag estimate (mine, rough).** On the cone every point of the cable moves on a circle; its speed grows
linearly from 0 at the load to V at the carrier, v(s) = V s/L. With cross-flow drag ½ ρ C_D d v² per unit length
(d cable diameter, C_D ≈ 1 for a cylinder):

  D_cable = ∫₀ᴸ ½ ρ C_D d (V s/L)² ds = **½ ρ C_D d V² · L/3**

d = 3 mm, V = 22 m/s, L = 60 m: D_cable ≈ 18 N per cable, about the **aircraft's own drag** in the steady glide
(18.4 N, my trim estimate): a 60 m cable roughly doubles each carrier's thrust. Strong reason for short cables.
Ways to shorten the cable: larger θ (L = r / sin θ shorter, but T = m_load g/(N cos θ) larger); the load itself
(μ > 0 tightens the circle, at higher speed); lower wing loading (airframe choice).

**8. Decision (2026-12-10).** The cable length is a **parameter**, not a constant. First Newton experiments at
**L = 30–40 m** (the r(μ) range for a moderate load, μ ≈ 0.5: r ≈ 32 m, L ≈ 37 m; keeps cable drag and segment
count down), and **L = 60 m** as the no-load worst case (φ_max = 45°, θ = 60°: a 30-60-90 triangle, r ≈ 50 m,
L = 2r/√3 ≈ 58 m → 60 m, h = L/2 = 30 m), to check that a long cable also works. Free-flight r is the conservative
choice: the carriers can fly it whatever the tension.

**9. What Newton handles and what we add (checked in the Newton 1.8 source, 2026-12-10).** Newton's cable is a
**rod**: `ModelBuilder.add_rod(rod=newton.Rod(...))` builds a chain of capsule rigid bodies connected by rod joints
with stretch, shear, bend and twist response (stiffness and damping per joint), solved by a Newton solver (VBD among
the cable examples).
- **Newton:** segment mass (capsule geometry and density), **gravity** on every segment, **elasticity** (from
  Young's modulus E, radius and Poisson's ratio ν or shear modulus G, or directly the rigidities EA, EI, kGA),
  **tension** and its dynamics (waves, sag, slack), and **collisions** of the segments through the same collision
  pipeline (cable–ground, cable–aircraft, cable–cable; §0.4 point 7).
- **Not in Newton (found no drag or wind in the solver):** **aerodynamic drag on the cable.** To add on the Warp
  side: a kernel that computes per-segment drag from the segment's velocity relative to the air (cross-flow
  component, ½ ρ C_D d ℓ_seg v_⊥²) and writes it as an external force on that segment's body, every step.
- **Offline (not in the simulation):** choosing the material and diameter (breaking strength vs. the expected
  tension, weight per metre, drag). The result enters the simulation only as numbers (radius, density, E, ν). A
  cheap in-sim check could flag tension above the rated load (later).

**10. Literature.**

| paper | L | notes |
|---|---|---|
| fixed-wing inverse dynamics (Sec. V) | 20 m | θ = 60°, r = 18.544 m, v₀ = 11.7 m/s, 2 kg, S = 0.25 m², C_Lα = 4.3; α ≈ 16° |
| geometry of coordinated trajectories | 0.8 m rest length | carriers on r = 1.2 m (abstract carriers) |
| cyclic nullspace coordination | 0.8 m, 1 m (sim), 0.5 m (quadrotor experiment) | lab scale |
| non-stop carriers, variable cable length | ≈ 1 m | lab scale |

No paper gives a realistic fixed-wing L. The inverse-dynamics paper's 20 m comes mainly from its **low speed** (r ∝
V²; without any cable, a 45° bank at 11.7 m/s already gives r ≈ 14 m < 18.5 m), and that speed is at or below its
own airframe's stall: with α_max = 12° (the paper's pre-stall range) C_L,max = 4.3 · 0.209 = 0.90 →
V_s = √(2 · 2 · 9.81 / (1.225 · 0.25 · 0.90)) ≈ 11.9 m/s (C_L,max = 1.0–1.2 gives 10.3–11.3 m/s). A realistic L for
their airframe with the method above (φ = 45°, θ = 60°, margin 1.2): V_s = 11.9 → V = 17.0 m/s, r = 29.5 m,
**L ≈ 34 m**; V_s = 10.3 → V = 14.7 m/s, r = 22.1 m, **L ≈ 26 m**. So ≈ 25–35 m, not 20 m.

## 0.6 Newton cable: first experiments (scratch, 2026-12-10; OPEN, to come back to)

> **2026-12-11: superseded in part. All later experiments, the real cause of the tension error (float32 position
> resolution × a stiff cable, not the mass ratio), the readouts and the open options are in
> `codes/memory/CABLE_SIMULATION_NOTES.md`.** The experiment-1 numbers and API lessons below remain valid.

Script: `codes/experiments/cable_exp1_hang.py` (copied from scratch 2026-12-10; exploratory, to be rewritten when
the cable work resumes.

**Experiment 1: static hanging cable.** 30 m cable, 30 segments of 1 m, top end on a fixed kinematic anchor
(stand-in for an aircraft), 10 kg load (sphere) on a ball joint at the bottom; gravity only; Newton's VBD solver,
Δt = 0.01 s with 10 substeps, 20 (and 100) solver iterations.

| | measured | expected (static) |
|---|---|---|
| cable mass | 0.206 kg | 0.206 kg |
| stability | settles in ≈ 5 s, no blow-up | — |
| load position | z = −30.207 m | −30.204 m (rest + 4.2 mm stretch) |
| total stretch | 4.5 mm | 4.2 mm |
| tension top → bottom, 20 iterations | 116 → 106 N | 100.1 → 98.2 N (+6 … +16 %) |
| tension top → bottom, 100 iterations | 96 → 86 N | 100.1 → 98.2 N (−5 … −12 %) |
| wall time | 7.6 ms/step (20 it.), 39 ms/step (100 it.), no CUDA graph | — |

Tension read from the solver's joint reaction (`solver.joint_lambda_lin`), equal to stretch × stiffness. Everything
is at rest (v = 0) but the forces are not at the static equilibrium; more iterations move the error, do not remove
it; the slope along the cable is wrong too (≈ 10 N top-to-bottom instead of 2 N). Positions are fine to the mm.
**The tension is not trustworthy yet, and tension is what goes back to the aircraft.** My guess at the time (WRONG, see CABLE_SIMULATION_NOTES.md §7): the
mass ratio (load 10 kg vs. 7 g per segment, ≈ 1450×), which iterative solvers like VBD handle badly (see VBD below).

**Choices made by me in the experiment (to revisit with the user):**
1. **Material "Dyneema-like"** (d = 3 mm, density 970 kg/m³, E ≈ 100 GPa; the experiment used my rough values;
   sourced values since 2026-12-11 in §0.5 symbols: E ≈ 110–114 GPa fibre, density 970 kg/m³):
   my choice, a common high-strength rope fibre. Newton has **no material library**: it takes numbers only (radius,
   density via the shape config, and E with ν or G, or the rigidities EA, EI, kGA, GJ directly). In the experiment
   the stretch stiffness was given directly as k = EA/ℓ_seg; bend stiffness 0 (a rope, not a rod).
2. **30 segments of 1 m:** my choice (round number). Open: how many segments are needed (accuracy of the shape and
   the waves vs. cost; mass per segment also affects the solver, see the mass ratio).
3. **Solver VBD:** my choice, because Newton's cable examples use it. Newton has other solvers (e.g. XPBD,
   Featherstone, MuJoCo); which ones support rod joints and give accurate tension is open.

**The cable model (what `add_rod` builds).** A chain of short rigid capsules (one rigid body per segment), connected
by **rod joints**; each joint acts like springs (with optional damping) for stretch (along the cable), shear
(sideways offset), bend and twist between neighbouring segments. Sag, swinging and waves come out of this chain plus
gravity. A discrete "elastic rod" model; the alternative of a single spring between aircraft and load would have no
cable mass, sag or waves.

**VBD in short (from memory: Chen et al., "Vertex Block Descent", SIGGRAPH 2024; the rigid-body/constraint version
AVBD: Giles et al., SIGGRAPH 2025; not checked).**
- One implicit-Euler time step is written as a **minimisation**: find the new positions that minimise
  (inertia term: stay close to where momentum would carry you) + (elastic energy of the springs) + (constraints).
- Solved **iteratively, one body at a time** (block coordinate descent): each body moves to its best position with
  its neighbours held fixed; bodies that are not neighbours are updated in parallel (graph colouring:
  `builder.color()`); repeated for a fixed number of iterations.
- Consequence: the result is only as accurate as the iterations allow. Along a chain, information moves about one
  body per iteration, so a long chain with a heavy end needs many iterations; with a fixed count the solver stops
  at an approximate state. Stable even with stiff springs (implicit), but not necessarily exact.
- Newton's default rigid path ("compliant ALM", augmented Lagrangian): each constraint carries a multiplier λ (the
  accumulated reaction force, `joint_lambda_lin`), and the effective stiffness is k_eff = k ρ / (k + ρ) with an
  internal conditioning parameter ρ. This λ is what we read as tension.

**API lessons (Newton 1.8), with what they mean:**
- **Bodies, joints, articulations.** A body is a rigid object; a joint connects two bodies (parent → child) and
  says how they may move relative to each other (ball = rotate freely about a point, free = anything, rod = the
  cable springs). An **articulation** is a tree of joints that Newton treats as one connected mechanism. Rule:
  every joint must belong to exactly **one** articulation; connected parts must be in the **same** one; its joint
  list must be in **increasing index order** (`sorted(...)` works).
- **`add_body` vs `add_link`.** `add_body` silently adds a free joint and its own articulation (fine for a lone
  body, wrong for something we connect). For connected parts use `add_link` (no joint) and add the joints
  ourselves, including a **root joint** for the first body (here `add_joint_free(child=anchor)`).
- **Kinematic anchor:** `add_link(is_kinematic=True)` + free root joint; Newton does not move it, we set its pose
  (same idea as our aircraft in the collision model, §0.4).
- **Rod:** `newton.Rod.create_straight(start, direction, length, segment_count, radius)`, then
  `builder.add_rod(rod=..., cfg=..., stretch_stiffness=..., bend_stiffness=..., wrap_in_articulation=False)` →
  (segment bodies, rod joints). Segment frame: local +Z along the cable, origin at the segment centre; its ends are
  at local z = ±ℓ_seg/2. Attach the ends with ball joints at those points.
- **Don't call `newton.eval_fk`** for this setup: it rebuilds the poses from the joint angles, and with all angles 0
  it flipped the whole chain upward (load on top). The poses set by the builder are already right.
- **Before `finalize`, call `builder.color()`** (VBD needs the colouring). Solver: `newton.solvers.SolverVBD(model,
  iterations=...)`; per substep `state_0.clear_forces()`, `solver.step(state_0, state_1, control, None, dt_sub)`,
  swap the two states. External forces (e.g. our cable drag) go into `state_0.body_f` (per body: force, torque,
  world frame).
- **Speed:** without CUDA graphs a single cable costs 7.6 ms/step (launch overhead again, `WARP_NOTES.md` §8); the
  Newton examples capture the substep loop in a graph (`wp.ScopedCapture`).

**Cable breaking and thickness (discussed 2026-12-10).**
- **Newton does not model failure:** a Newton cable stretches under any tension and never snaps.
- **Decision: a tension above the rated load is flagged like a collision** (§0.4): a new crash reason
  "cable broken", the environment ends (frozen, `done[e] = 1`), recorded with its step; possibly a near-miss-like
  warning band below the breaking load (e.g. tension above a fraction of it), to decide when implemented. Needs a
  reliable tension reading first (the open accuracy issue above).
- **Diameter chosen offline:** the thinnest cable whose breaking load is well above the expected tension, with a
  margin for dynamic peaks (snap loads when a slack cable goes taut; rope practice uses factors of roughly 5–10,
  from memory, not sourced). Strength grows with d², drag only with d, so thinner is better as long as it holds.
- Dyneema breaking loads: 3 mm SK78 rope ≈ 8.4–13 kN depending on maker and test (sourced, §0.5 symbols); 1 mm
  ≈ 1 kN (my scaling by d², not sourced). With the 10 kg test
  load (≈ 100 N) even 1 mm has a large margin: the 3 mm of the experiment is oversized.
- **Cable drag cannot be neglected even for thin cables** (D_cable ≈ ½ ρ C_D d V² L/3, §0.5 point 7; V = 22 m/s,
  L = 35 m, C_D ≈ 1):

| d | cable drag | vs. aircraft drag (≈ 18 N) |
|---|---|---|
| 3 mm | ≈ 10 N | ≈ 55 % |
| 1 mm | ≈ 3.5 N | ≈ 19 % |
| 0.5 mm | ≈ 1.7 N | ≈ 9 % |

  V² and L keep it at 10–20 % of the aircraft's drag, and it acts most at the carrier end. Keep the drag term (one
  small Warp kernel, §0.5 point 9); first cable-on-carrier experiments may run without it and add it right after.

**Next experiments (agreed 2026-12-10):** (1) tension accuracy: vary iterations, substeps, segment count, cable vs.
load mass; if the mass ratio is the cause, consider reading the force on the aircraft another way (e.g. from the
motion of the load and the top segment) instead of the solver's λ; (2) moving anchor on the 50 m circle at 22 m/s
(the real case): cable shape and tension; (3) runtime with CUDA graphs.

## 0.7 Load dynamics (agreed and implemented 2026-12-12; not validated; in `main.py` since 2026-12-13, tests "G", "H")

**Code.** `codes/sim/load.py`: `load_derivatives` (the equations below), struct `Load` (state, cable forces, constants and
histories in one kernel argument), kernel `load_step` (same RK4 as the carriers, §2.6; freeze when `done`, §0.4).
`LOAD_BOX` and `inertia_box` in `sim/params.py`. Separate kernel, not inside `carrier_step`: the cable forces are fixed
over the step, so the order of the two updates does not matter, and the load can be tested alone. Measured with a
stand-in for the carrier kernel: the extra launch costs ≈ 0.5 µs per step up to 512 environments, ≈ 6 µs at 4096,
against ≈ 1 ms per step with collisions; to re-time with the real kernel. Test script: `codes/experiments/load_test.py`.

**Model.** One load per environment, a 6-DoF rigid body. State: p_L, v_L (world), R_L (body → world), ω_L (body);
body-frame origin at the load's CoM. Cable i is attached at a constant point b_i (load body frame) and pulls on the
load with the force f_i (world frame); it passes on no moment.
- Translation: v̇_L = g + (1/m_L) Σ f_i
- Rotation: ω̇_L = I_L⁻¹ ( Σ b_i × (R_Lᵀ f_i) − ω_L × I_L ω_L )
- Attachment point in the world (for the cable ends): a_i = p_L + R_L b_i, ȧ_i = v_L + R_L (ω_L × b_i)

Newton–Euler equations. Same wrench as the group's moving-load paper (`References/p2025ut_non_stop_carriers_moving_load.pdf`:
dynamics eqs. 5–6, wrench and grasp matrix eqs. 7–8; attachment kinematics cf. eqs. 1–2).

**Load used (changed 2026-12-13, user: wide load).** Uniform solid box, m_L = 10 kg, sides **5 × 5 × 0.2 m** (also its
collision shape later); n = 4 attachments at the top corners b_i = (±2.5, ±2.5, +0.1) m. Reason: carriers (wingspan 2.9 m)
can fly straight above their attachment points without touching. Inertia, solid cuboid with sides a, b, c:
I_xx = m(b² + c²)/12 = 10 (5² + 0.2²)/12 = **20.87**, I_yy the same, I_zz = m(a² + b²)/12 = **41.67 kg·m²** (computed by
`inertia_box`). Until 2026-12-12 the box was 1.7 × 1.7 × 0.2 m (2.44, 2.44, 4.82 kg·m²; corners 1.2 m from the centre as in
van Goor's second simulation): numbers of that date (rocking test 3.13 s, test G at 30°) belong to the small load.

**Left out for now (to do, `PROJECT_PLAN.md` §8.0 item 2e):** aerodynamic drag on the load; ground contact (the load
starts in the air; touching the ground counts as a crash).

**Checks agreed, before any cable is connected:** (1) no forces: free fall z = −½ g t²; (2) four vertical forces m_L g/4:
stays at rest; (3) same forces, small tilt: CoM at rest, load rocks with period 2π √(I_xx/(m_L g h)) (≈ 9.16 s;
3.13 s with the old small load), h = 0.1 m the height of the attachment plane above the CoM.

---
---

# Part A: Rotational dynamics (Modules 1–2)

## Module 1: control surfaces → aerodynamic torque

(paper Step 9 / eq. 27 and Step 8 / eq. 12, run forwards — eqs. 25–26, 28 are the inverse and are not used)

### 1.1 Overview

**Inputs**

- Controls: u = (δ_a, δ_e, δ_r)ᵀ — saturated to deflection limits
- States: v^W, R, ω^B = (p, q, r)   (initial conditions at t = 0, integrated values after)
- Environment: w^W

**Constants inside**

- B_eff: C_ℓδa, C_ℓδr, C_mδe, C_nδa, C_nδr   (§1.2.1)
- C_passive: C_ℓ0, C_m0, C_n0, C_mα, C_ℓβ, C_nβ, C_ℓp, C_mq, C_nr, C_ℓr, C_np   (§1.2.2)
- Geometry: b, c̄   (§1.2.2)
- Air / wing: ρ, S   (§1.2.3)
- Regularisation: ε (small airspeed floor, paper after eq. 6)

**Inside, in order**

1. Air data: V_a, ẽ_a^B, α, β, q̄ from the shared block (Part 0, §0.2), computed once per step and passed in
   (the definitions in §1.4 below are kept for reference)
2. **FRD sandwich, bottom (§1.3b):** ω_FRD = (p, −q, −r); α, β and the saturated u = (δ_a, δ_e, δ_r) unchanged
3. C_passive(α, β, ω) — B&M passive moment equations (§1.2.2), verbatim in FRD with the printed numbers
4. B_eff u — B&M control terms (§1.2.1), same
5. C = C_passive + B_eff u   (eq. 27)
6. Dynamic pressure q̄ from the shared air data block (§0.2); rate terms use V = max(V_a, ε)
7. Aerodynamic torque, eq. 12 **without the D_ω ω^B term** (§1.3), in FRD: m_FRD = q̄ S ( b C_ℓ , c̄ C_m , b C_n )ᵀ
8. **FRD sandwich, top:** τ_aero^B = (ℓ, −m, −n)   (FLU)

**Output**

- τ_aero^B ∈ ℝ³ — aerodynamic moment about the CoM, body frame [N·m]
- (intermediate, useful for logging/debugging: C = (C_ℓ, C_m, C_n)ᵀ, α, β, V_a, q)

**Open items touching this module:** D_ω drop to confirm with professor (§1.3); FRD→FLU handled by the sandwich
(§1.3b; the flip rule is on the professor list, `PROJECT_PLAN.md` §8.1); deflection limits δ_max unsourced
(placeholder 0.5 rad); not yet validated (tests C1/C2, `PROJECT_PLAN.md` §7.1b).

**Data now sourced (2026-12-02):** all coefficients, b, c̄, S, ρ from the repo Aerosonde set (Part C.4b); the
"[ ] sourced from: ______" blanks in §1.2 below are filled by that.

**Implementation check (Warp):** no red flags. Pure per-aircraft algebra (Rᵀv, norm, atan2, max, 3×3·u, clamp,
scalar q, componentwise scaling of a vec3), one thread per aircraft; constants in a struct (or per-aircraft arrays
later); float32 fine; differentiable except the kinks at the ε floor and the u clamp.

---

### 1.2 Data to source

#### 1.2.1 B_eff — control effectiveness matrix (5 numbers)

**Where it enters (paper, eq. 27):** C = C_passive(α, β, ω^B) + B_eff(α) u

**Control input:** u = (δ_a, δ_e, δ_r)ᵀ — aileron, elevator, rudder (conventional airframe).

**Source model — Beard & McLain, *Small Unmanned Aircraft*, ch. 4 (FRD convention), control terms only:**

- Roll:  C_ℓ ⊃ C_ℓδa δ_a + C_ℓδr δ_r
- Pitch: C_m ⊃ C_mδe δ_e
- Yaw:   C_n ⊃ C_nδa δ_a + C_nδr δ_r

(full moments: ℓ = ½ρV_a²S b C_ℓ,  m = ½ρV_a²S c̄ C_m,  n = ½ρV_a²S b C_n)

In B&M these derivatives are **constants**, so B_eff is constant (no α-dependence to start).

**Matrix structure:**

```
              δ_a      δ_e      δ_r
C_ℓ (roll)  [ C_ℓδa     0      C_ℓδr ]
C_m (pitch) [   0     C_mδe      0   ]
C_n (yaw)   [ C_nδa     0      C_nδr ]
```

Zeros from left–right symmetry: elevator (symmetric) → pitch only; aileron, rudder (antisymmetric) → roll/yaw only.
Cross terms: C_nδa = adverse yaw; C_ℓδr = roll from rudder (fin above CoM).

**Numbers needed:** C_ℓδa, C_ℓδr, C_mδe, C_nδa, C_nδr  — [ ] sourced from: ______

**Candidate source:** B&M itself gives a parameter set for an example airframe (the Aerosonde UAV,
in the book's airframe-parameters appendix / supplement) — includes these control derivatives, the rest of the
moment model, and inertia. Check the edition for the exact table.

**Also needed with it:** deflection limits δ_a,max, δ_e,max, δ_r,max (saturation is applied on u).

**Convention note:** B&M is FRD, the paper is FLU. Per the paper's footnote 2 (below eq. 26), the C_m and C_n rows
flip sign; C_ℓ is unchanged. Deflection sign conventions: checked, physical definitions kept (§1.3b).

#### 1.2.2 C_passive — passive moment coefficients (11 + 2 constants)

**Where it enters (paper, eq. 27):** C = C_passive(α, β, ω^B) + B_eff u

**Source model — Beard & McLain, ch. 4 (FRD), non-control terms:**

- C_ℓ,passive = C_ℓ0 + C_ℓβ β + C_ℓp (b/2V_a) p + C_ℓr (b/2V_a) r
- C_m,passive = C_m0 + C_mα α + C_mq (c̄/2V_a) q
- C_n,passive = C_n0 + C_nβ β + C_np (b/2V_a) p + C_nr (b/2V_a) r

**Aerodynamic constants (11):**

| Constant | Meaning |
|---|---|
| C_ℓ0, C_m0, C_n0 | moments at zero α, β, rates (C_ℓ0, C_n0 ≈ 0 for a symmetric airframe) |
| C_mα | pitch stiffness |
| C_ℓβ, C_nβ | roll / yaw response to sideslip (dihedral effect, weathercock stability) |
| C_ℓp, C_mq, C_nr | rate damping |
| C_ℓr, C_np | roll–yaw cross-coupling through rates |

[ ] sourced from: ______  (candidate: B&M Aerosonde set, same as §1.2.1)

**Geometric constants (2):** b (wingspan), c̄ (mean aerodynamic chord). [ ] sourced from: ______

**Convention note:** same FRD→FLU sign care as §1.2.1 (C_m, C_n flip; rates q, r to be checked).

#### 1.2.3 Air density and wing area (2 constants)

**Where they enter:** q = ½ ρ V_a² (eq. 6) and τ_aero = q S (…) (eq. 12)

- ρ — air density. Paper uses ISA sea level, ρ = 1.225 kg/m³ (Sec. V).
- S — wing reference area. Paper gives values (Sec. V example: 0.25 m²; Table IV Class A: 0.80 m²) — must match
  the airframe chosen for §1.2.1–1.2.2.

[ ] sourced from: ______

---

### 1.3 Modelling decision — drop D_ω ω^B from eq. 12

- Paper eq. 12 has a rate-damping term D_ω ω^B, "capturing stability derivatives (e.g., l_p, m_q, n_r)".
- In our model, rate damping is already in C_passive (§1.2.2): C_ℓp, C_mq, C_nr (plus C_ℓr, C_np).
- Keeping both would count damping twice → **D_ω term dropped.**
- [ ] **To confirm with professor.**
- Side note: the paper is inconsistent on the sign of D_ω (Sec. II: D_ω ⪯ 0; Sec. III givens: D_ω ⪰ 0). Moot once
  the term is dropped.

---

### 1.3b FRD → FLU conversion of the moment model (agreed 2026-12-02)

**Preferred framing (professor, 2026-12-03): a rigid-body transformation between the two body frames.**
T = diag(1, −1, −1) = R_x(π), the rotation by π about the shared x-axis (proper, det T = +1, T = Tᵀ = T⁻¹). So
every vector and pseudo-vector transforms the same way: v_FRD = T v_FLU for velocity, force, ω and τ; tensors as
I_FRD = T I_FLU Tᵀ, which flips exactly the entries with one y or z index (I_xz, I_xy) and gives the +0.1204 of
§2.2 directly. The code (the sandwich below) is unchanged; the coefficient-flip rule below is the same thing seen
term by term.

**Control-surface sign definitions (B&M §4.2.1, read from the book):** positive deflection by the right-hand rule
about the hinge axis in FRD: elevator (hinge along body y, right) positive = **trailing edge down**; rudder (hinge
along body z, down) positive = **trailing edge left**; ailerons positive = trailing edge down on each, with
δ_a = ½(δ_a,left − δ_a,right), i.e. positive δ_a = left aileron down, right aileron up. Resulting moments in FRD
(end of B&M §4.2): +δ_e → nose-down pitch (C_mδe < 0), +δ_a → right-wing-down roll (C_ℓδa > 0), +δ_r → nose-left
yaw (C_nδr < 0). **Decision: we keep these physical definitions**, so deflections, like α and β, need no flip.

**Rules:** in FLU, p stays, q and r flip; C_ℓ stays, C_m and C_n flip; α, β, δ stay. A term flips if exactly one of
(its moment axis, its variable) flips.

FLU form of the B&M moment model (flipped terms in bold):

- C_ℓ = C_ℓ0 + C_ℓβ β + C_ℓp (b/2V) p **− C_ℓr (b/2V) r** + C_ℓδa δ_a + C_ℓδr δ_r
- C_m = **−C_m0 − C_mα α** + C_mq (c̄/2V) q **− C_mδe δ_e**
- C_n = **−C_n0 − C_nβ β − C_np (b/2V) p** + C_nr (b/2V) r **− C_nδa δ_a − C_nδr δ_r**

C_mq and C_nr keep their sign (axis and rate both flip). Here p, q, r are the FLU components of ω^B and the
coefficient values are B&M's (FRD) numbers as printed.

**Implementation (decided 2026-12-02, the user's idea): the "FRD sandwich", used for both moments and forces.**
Instead of flipping coefficients, convert the inputs to FRD, evaluate B&M's equations **verbatim with the printed
numbers**, and convert the outputs back. FLU ↔ FRD body axes: T = diag(1, −1, −1) (its own inverse).
1. ω_FRD = T ω = (p, −q, −r); α, β, δ unchanged (physical definitions);
2. moments m_FRD from eqs. 4.15–4.16 (and the pitch moment of 4.5), forces f_FRD from eqs. 4.18–4.19;
3. τ_aero^B = T m_FRD = (ℓ, −m, −n), F_aero^B = T f_FRD = (f_x, −f_y, −f_z).

Mathematically identical to the coefficient flips above: the FLU equations and the flip table are exactly what you
get by pushing T through B&M's equations, so they remain here as the explanation. Why the sandwich: the code
equations are literally the book's (checkable line by line), the numbers are as printed (no conversion function, no
per-coefficient rule), and there is one sign rule (T on vectors). It also makes comparison with mavsim direct.

| | variable doesn't flip (1, α, β, p, δ) | variable flips (q, r) |
|---|---|---|
| C_ℓ (axis stays) | same | flip (C_ℓr) |
| C_m, C_n (axis flips) | flip | same (C_mq, C_nr) |

### 1.3c Implementation status (2026-12-02)

- `codes/sim/params.py`: `MomentCoeffs` (`@wp.struct`: the 16 moment coefficients + b, c̄, S) and `AEROSONDE_FRD`
  (repo numbers as printed, FRD), filled by `coeffs_from_dict` (no sign changes; FRD sandwich, §1.3b).
- `codes/sim/rotational.py`: `aero_torque(alpha, beta, V_a, qbar, omega_B, u, c, eps)`: ω → FRD with T, B&M's
  moment equations verbatim, m_FRD = q̄ S (b C_ℓ, c̄ C_m, b C_n) (eq. 12 without D_ω), τ = T m_FRD. Switching from
  coefficient flips to the sandwich gave bit-identical results (as expected). The rate terms use V = max(V_a, ε). The dynamic pressure is called `qbar` inside, since q is also the
  pitch rate.
- `codes/sim/carrier_kernel.py`: new input u (δ_a, δ_e, δ_r) per aircraft, clamped once to ±delta_max (placeholder 0.5 rad
  each, unsourced) before use, so the future B&M force model sees the same saturated deflections.
- Checks so far: with ρ = 0, test B is bit-identical to before (wiring OK); with air on, the aircraft feel strong
  aerodynamic moments (expected). **Not yet validated numerically or physically**: tests C1/C2 parked in
  `PROJECT_PLAN.md` §7.1b.

### 1.4 Variables

**Air-data variables** (computed from the state every step; no initial conditions of their own):

- V_a = ‖v_a^B‖, with v_a^B = Rᵀ(v − w)   (eqs. 4–5) — airspeed magnitude
- α — angle of attack (eq. 8)
- β — sideslip angle (eq. 9)
- q — dynamic pressure, q = ½ ρ V_a²   (eq. 6)

**Angle of attack α — eq. 8:**

α = atan2( −e_a^B · n^B , e_a^B · c^B )

**Sideslip angle β — eq. 9:**

β = atan2( −e_a^B · s^B , √(1 − (e_a^B · s^B)²) )

where, for both, e_a^B comes from eqs. 4–5:

- v_a^W = v^W − w^W,  e_a^W = v_a^W / ‖v_a^W‖  (‖v_a^W‖ > 0)   (4)
- v_a^B = Rᵀ v_a^W,   e_a^B = Rᵀ e_a^W   (‖v_a^B‖ > 0)   (5)

and c^B (chord/forward), s^B (span/left), n^B (wing-plane normal/up) are a right-handed (in such order) triad
of unit vectors fixed in B: (c^B, s^B, n^B) = (e₁^B, e₂^B, e₃^B) — FLU convention.

Ingredients: aircraft velocity v, wind w, attitude R.

**States (need initial conditions):**

- ω^B = (p, q, r) — body angular velocity → ω₀
- v^W — aircraft (CoM) velocity, world frame → v₀
- R — attitude (body → world) → R₀

(α, β, V_a at t = 0 follow from v₀, R₀ and w(0).)

**Exogenous inputs (environment, prescribed — not states, not controls):**

- w^W — wind velocity, world frame; w(t), or a field w(t, p) (paper eq. 4; w = 0 if unknown)

---
---

## Module 2: torque → angular velocity and attitude

(paper eq. 3, rotational dynamics in the body frame, and eq. 1, attitude kinematics — run forwards;
eqs. 24–25 are their inverses and are not used)

### 2.1 Overview

**Inputs**

- τ_aero^B — output of Module 1
- τ_prop^B = 0, τ_ext^B = 0   (assumed for now, §2.3)
- States: ω_k^B, R_k — angular velocity and attitude at the current step (ω₀, R₀ at t = 0)

**Constants inside**

- I_B — inertia matrix, body frame (§2.2)
- Δt — integration time step

**Inside, in order**

1. Rotational dynamics, eq. 3:

   I_B ω̇^B + ω^B × (I_B ω^B) = τ_prop^B + τ_aero^B + τ_ext^B   (3)

   solved for the angular acceleration:

   ω̇^B = I_B⁻¹ ( τ_aero^B + τ_prop^B + τ_ext^B − ω^B × (I_B ω^B) )

   (ω^B × (I_B ω^B) = gyroscopic term.)

2. Attitude kinematics, eq. 1:

   Ṙ = R [ω^B]×   (1)

3. Loop: from (R_k, ω_k) → ω̇_k (step 1), Ṙ_k (step 2) → integrate → (R_{k+1}, ω_{k+1}) → next step.

**Discretisation**

- Angular velocity:

  ω_{k+1}^B = ω_k^B + Δt · ω̇_k^B   (explicit Euler as the starting choice)

- Attitude — Ṙ is applied as a rotation, not added (my recommendation; the paper does not discuss integration):

  R_{k+1} = R_k · exp(Δt [ω_k^B]×)

  with exp of a skew matrix given in closed form by Rodrigues' formula, written with the unnormalised
  Ω = Δt [ω]× so no axis k = ω/‖ω‖ (division by ‖ω‖) is needed:

  exp(Ω) = I + A(θ) Ω + B(θ) Ω²,   θ = Δt ‖ω‖,   A(θ) = sin θ / θ,   B(θ) = (1 − cos θ) / θ²

  Numerically stable evaluation (small θ): A and B are 0/0 at θ = 0 and 1 − cos θ loses precision, so below a
  threshold θ < θ_s use their Taylor series:

  A(θ) ≈ 1 − θ²/6 + θ⁴/120,   B(θ) ≈ 1/2 − θ²/24 + θ⁴/720

  **Implemented form of B (2026-12-01; standard trigonometric identity, not from the paper):** above the threshold,
  B is computed as B(θ) = 2 (sin(θ/2) / θ)², using 1 − cos θ = 2 sin²(θ/2). Computing 1 − cos θ directly subtracts
  two nearly equal numbers for small θ, which in float32 loses most significant digits just above θ_s; the sine form
  has no subtraction. Implementation: `so3_exp(phi)` with φ = Δt ω, and `orthonormalise(R)`, both in
  `codes/sim/rotational.py` (kept with Module 2 by choice; the rigid load will need them too, build stage 3).
  Tested against a float64 Rodrigues reference: errors ≤ 1·10⁻⁷ across θ = 0, 10⁻⁵, both sides of θ_s, and large
  angles, with no jump at the branch switch; exp of +90° about y maps e₁ to −e₃ (nose down, as expected in FLU).

  (Why not the first-order I + Δt[ω]×: it is not exactly a rotation — error O(θ²) per step — so it reintroduces the
  SO(3) drift, and small ‖ω‖ is the common case, e.g. steady straight flight. θ_s to be chosen with the float
  precision at implementation; ~1e-2 is reasonable in float32 with terms up to θ⁴.)

- Renormalisation of R (safeguard): exp(Ω) is exactly a rotation only in exact arithmetic; in floating point
  (float32 especially) round-off in the repeated products R_k · exp(Ω) slowly accumulates and R drifts off SO(3).
  So after the update, re-orthonormalise R, e.g. Gram–Schmidt on the columns (c, s, n):

  c ← c / ‖c‖,   s ← (s − (c·s) c) / ‖s − (c·s) c‖,   n ← c × s

  (cheap: a few dot/cross products per aircraft; can be done every step or every N steps. Alternatives: SVD
  projection R ← U Vᵀ — more expensive; or store attitude as a quaternion and normalise it.)

  Why: the naive Euler update R_{k+1} = R_k + Δt Ṙ_k leaves SO(3) — columns drift from unit length / orthogonality
  and the error accumulates. A product of rotations is always a rotation, so R stays on SO(3). To first order
  exp(Δt[ω]×) = I + Δt[ω]×, i.e. the same as the Euler step, without the drift. Exact if ω is constant over the step.

- Note: eq. 3 gives the exact instantaneous ω̇; Δω/Δt = ω̇ only for explicit Euler. The integration scheme is one
  global choice for all states (ω, R, v, p).
- **Decision (for now): forward (explicit) Euler for all states** — simplest start, not the most accurate. The R
  update above is the same scheme on SO(3) ("Lie–Euler"): it uses only ω_k, held constant over the step, and is
  first-order like the ω update. Upgrading later (e.g. RK4) means upgrading all states together, with a rotation-group
  version for R. **⚠ Measured to be inaccurate for fast rotation (§2.5).** **Superseded 2026-12-07: RK4 for all
  states, §2.6.**

**Output**

- ω̇_k^B — angular acceleration (logging/debugging)
- ω_{k+1}^B, R_{k+1} — angular velocity and attitude at the next step (fed back to Module 1)

**Implementation check (Warp):** no red flags. I_B⁻¹ is constant → precompute once (no per-step inversion); one
mat33·vec3, one cross product, one axpy, and Rodrigues (sin, cos, two mat33 products) per aircraft — or the
equivalent with Warp's quaternion built-ins. Small-‖ω‖ branch is a simple if. Mild flag: explicit Euler needs Δt
small relative to the fastest rotational mode (roll damping of a small UAV can be fast) — check once inertia and
damping numbers are in.

### 2.2 Data to source — I_B (4 numbers)

- Constant, symmetric, positive definite, expressed in the body frame (paper Table II: "pos-def, const.").
- Left–right symmetry ⇒ I_xy = I_yz = 0. Remaining: **I_xx, I_yy, I_zz, I_xz.**

```
       [  I_xx    0    -I_xz ]
I_B =  [   0     I_yy    0   ]
       [ -I_xz    0     I_zz ]
```

(sign convention of the off-diagonal term as in B&M: I_xz = ∫ x z dm appears with a minus sign in the matrix.)

[ ] sourced from: ______  (candidate: B&M Aerosonde set, same as §1.2.1)

**Convention note (my derivation — to check):** FRD → FLU flips the y and z axes, so I_xx, I_yy, I_zz are unchanged
and I_xz = ∫ x z dm **changes sign**.

**Used in the code (2026-12-02, placeholder, Aerosonde J values from B&M Table E.2 / mavsim):** B&M's FRD matrix has
−J_xz = −0.1204 off the diagonal; in FLU the product ∫ x z dm flips sign, so the entry becomes **+0.1204**:

```
       [ 0.8244   0      +0.1204 ]
I_B =  [ 0       1.135    0      ]     (FLU, kg·m²; inverse computed once on the host)
       [+0.1204   0       1.759  ]
```

Diagonal entries are integrals of squares and don't change. Physically the same mass distribution, written in other
axes. The rotation tests don't depend on this sign (any symmetric positive-definite I_B works), but the real dynamics
do. **[ ] To confirm with professor** (with the general FRD→FLU rule, Part C issue 5).

### 2.3 Modelling assumptions — τ_prop = 0, τ_ext = 0 (for now)

- τ_prop^B: propeller reaction torque (paper eq. 13, τ_prop(u)). Set to 0; model later.
- Thrust line through the CoM (noted 2026-12-07): thrust T R e₁ acts at the CoM, so it adds no moment. A real
  propeller sits at an offset h above/below the CoM, giving a pitching moment ≈ h T (motor below the CoM → nose up),
  so throttle would also shift the trim α and the speed. Ignored until the basic physics is confirmed.
- Thrust independent of airspeed (no propeller model): T is commanded directly. Ignored for now, same reason.
- τ_ext^B: external moment. 0 for a tether attached at the CoM (paper's setup). If attached at r^B off the CoM:
  τ_ext^B = r^B × Rᵀ f_ext^W (paper, after eq. 3). Model later.

### 2.4 Variables

**States (need initial conditions):** ω^B → ω₀, R → R₀ (already listed in §1.4). Both are integrated in this module.

### 2.5 Implementation status and a MAJOR finding (2026-12-02)

**Implemented:** `rotational_dynamics` (eq. 3 → ω̇, slots for τ_aero, τ_prop, τ_ext; τ_prop = τ_ext = 0 passed by the
kernel), `so3_exp`, `orthonormalise`, and `aero_torque` (Module 1, B&M via the sandwich since 2026-12-02, §1.3c), all
in `codes/sim/rotational.py`; wired into the `carrier_step` kernel (then called `step`): ω and R are now state, updated by explicit Euler
(ω_{k+1} = ω_k + Δt ω̇_k) and Lie–Euler (R_{k+1} = orthonormalise(R_k exp(Δt[ω_k]×))). Placeholder I_B as in §2.2.
`codes/main.py` has a switch `TEST = "A" | "B"`.

**Note on the test results below:** they were obtained **without aerodynamics** (before Module 1 existed, or
equivalently with ρ = 0, which makes all aerodynamic forces and torques zero). With air on, the aircraft are no
longer torque-free, so these exact references (spins, conservation) no longer apply; rerun with ρ = 0 to reproduce.

**Test A (static R: ω₀ = 0, Module 3 thrust cases):** R stays exactly R₀ (drift 0.0, bit-identical); all Module 3
checks unchanged. Wiring Module 2 in broke nothing.

**Test B (rotation, T = 0 so translation is free fall, Δt = 0.01 s, 10 s):**
- Spins about the principal body y-axis (ω₀ = (0, 2, 0): closed-form branch; (0, 0.5, 0): Taylor branch): R matches
  the exact R₀ exp(t[ω₀]×) to ≤ 9·10⁻⁷ at every step, ω stays exactly ω₀. The exp map, the product order R_k·exp(·)
  and the renormalisation are correct. ‖RᵀR − I‖ ≤ 5·10⁻⁷ for all aircraft.
- **Torque-free tumbling** (ω₀ = (1, 0.5, −0.8) and (3, 1, 2), not along a principal axis), compared with a
  high-accuracy float64 reference (RK4, step Δt/100; dry run, not yet in the code):

  | ‖ω₀‖ | attitude error at 1 s | 5 s | 10 s | energy gain (10 s) | world angular momentum change |
  |---|---|---|---|---|---|
  | ≈ 1.4 rad/s | 0.19° | 1.0° | **3.4°** | +1.8 % | 0.9 % |
  | ≈ 3.7 rad/s | 0.85° | **21°** | **89°** | **+19 %** | 6.9 % |

  **Extended (2026-12-03), realistic rates and long horizons.** float64 numpy dry run of the same scheme (Euler +
  Lie–Euler), ω₀ along (1, 0.5, −0.8), against RK4 (Δt = 10⁻⁴ up to 10 s, 10⁻³ to 60 s; the 1.4 rad/s row
  reproduces the Warp results above). Script: scratchpad `euler_rates60.py` (not in the repo). Attitude error:

  | ‖ω₀‖ | Δt | 1 s | 10 s | 30 s | 60 s |
  |---|---|---|---|---|---|
  | 0.2 rad/s (11°/s) | 0.01 | 0.004° | 0.03° | 0.12° | 0.37° |
  | 0.5 rad/s (29°/s) | 0.01 | 0.03° | 0.22° | 1.4° | **5.4°** |
  | 1.0 rad/s (57°/s) | 0.01 | 0.10° | 1.3° | 11° | **43°** |
  | 1.4 rad/s (79°/s) | 0.01 | 0.19° | 3.4° | 28° | **112°** |
  | 0.5 rad/s | 0.001 | 0.003° | 0.02° | 0.14° | 0.54° |
  | 1.0 rad/s | 0.001 | 0.01° | 0.13° | 1.1° | 4.2° |
  | 1.4 rad/s | 0.001 | 0.02° | 0.34° | 2.8° | 11° |

  The error grows much faster than linearly in time; Δt = 0.001 gives exactly 10× less (first order) for 10× the
  cost. 3.7 rad/s (≈ 210°/s) is aerobatic and was dropped from the meeting document as unrealistic.

  **Time step vs. the fastest mode (my estimate, 2026-12-03, Aerosonde, not measured in the sim):** roll
  subsidence λ ≈ q̄ S b C_ℓp (b/2V) / I_xx ≈ −23 s⁻¹ at 25 m/s, −32 s⁻¹ at 35 m/s, so τ ≈ 0.03–0.045 s; the
  short period is slower (ω ≈ 10 rad/s). At Δt = 0.01, |λΔt| ≈ 0.23–0.32: explicit Euler's per-step error
  ≈ (λΔt)²/2 ≈ 3–5 % (needs Δt ≲ τ/10 ≈ 0.003 s, so 0.001 s in practice), RK4's ≈ (λΔt)⁵/120 ≈ 10⁻⁵ (fine at
  0.01 s). A stiff cable (frequency √(k/m)) may set a tighter limit regardless of the scheme. Settles the "mild
  flag" at the end of §2.1.

**Diagnosis (derived, confirmed numerically):** not a code bug; it is explicit Euler. Euler holds the rates constant
over a step. Per step it drops ½Δt² ω̈ in the ω update and ½Δt² ω̇ in the R update (the rotation vector over a step
is ≈ Δt ω + ½Δt² ω̇), the same structure as position dropping ½Δt² a in Module 3. For a clean spin ω̇ = 0, so
nothing is dropped. For tumbling, ω̇ = f(ω) depends on ω (the gyroscopic term mainly turns ω's direction), so errors
feed back (wrong ω → wrong ω̇ → wrong R) and compound. Energy: E_{k+1} = E_k + ½Δt² ω̇_kᵀ I ω̇_k, since ωᵀIω̇ = 0
torque-free, so explicit Euler **always adds energy** to free rotation; measured/predicted growth = 1.0001.
**Warning:** the translational part looked tame only because a was constant; with aerodynamics (stage 3) a depends
on v and R, and the same feedback appears there.

**Physics noted (standard result):** principal moments of the placeholder I_B ≈ 0.81, 1.135, 1.77 kg·m² (my
calculation). The body y-axis has the intermediate moment, so spins about it are unstable (tennis-racket /
Dzhanibekov effect): a small disturbance grows as δ̈ = Ω² (I₂ − I₁)(I₃ − I₂)/(I₁I₃) δ > 0 and the body flips
periodically. The test spins stayed clean only because their x, z components are exactly zero. A perturbed spin with
the known flip period is a good future test of the gyroscopic term.

**Decision (professor, 2026-12-03): RK4 is the standard integrator.** SO(3) variant chosen 2026-12-07: RKMK4
with Forster's right Jacobian, full derivation in §2.6. Still open: how it fits with Newton (cables, collisions),
which will also be used (`PROJECT_PLAN.md` §8.0).

**Consequence (2026-12-02, before the decision):** the integrator choice and Δt must be settled before the simulator is trusted (PROJECT_PLAN §7.1
and §8.1, to discuss with the professor). Parked until then: chunk 36 (energy/momentum checks in the code), the
high-accuracy reference as the "A" for tumbling (dry runs done, see the extended table above), and the remedies (smaller Δt, Lie-group RK4,
semi-implicit/symplectic schemes).

### 2.6 RK4 on SO(3): RKMK4 (decided and implemented 2026-12-07; not validated)

**Sources.** [F] C. Forster, L. Carlone, F. Dellaert, D. Scaramuzza, "On-Manifold Preintegration for Real-Time
Visual–Inertial Odometry," IEEE Trans. Robotics 33(1), 1–21, 2017: J_r and the Exp identity in point 3. Classical
RK4 (any textbook). Rodrigues (§2.1). Everything else below is derived here; own steps are marked.

**In short.** It is normal RK4 with one twist. Lie–Euler holds ω constant:

  R_{k+1} = R_k exp(Δt [ω_k]×)

RK4 uses the same formula with an **effective ω** for the step, a weighted average of stage rates φ̇_i:

  R_{k+1} = R_k exp(Δt [φ̇_avg]×),   φ̇_avg = (1/6)(φ̇₁ + 2φ̇₂ + 2φ̇₃ + φ̇₄)

The twist: the stage rates are not simply ω_i. They are φ̇_i = J_r(φ_i)⁻¹ ω_i (Forster, point 3); only at the
start of the step (φ = 0) is φ̇ = ω. Rodrigues builds the stage attitudes R_i and the final R_{k+1}.

**0. Starting point.** Attitude kinematics (eq. 1), ω in the body frame:

  Ṙ = R [ω]×

So far we integrate it with Lie–Euler (§2.1), which holds ω constant over the step:

  R_{k+1} = R_k exp(Δt [ω_k]×)

This is first order, like p_{k+1} = p_k + Δt v_k. Goal: the RK4 version.

**1. The problem.** Classical RK4 ends with a weighted sum of slopes:

  x_{k+1} = x_k + (Δt/6)(K₁ + 2K₂ + 2K₃ + K₄)

This works for p, v, ω (vectors). It does not work for R: a sum of rotation matrices is not a rotation, so R
would leave SO(3), the same problem as plain Euler (§2.1).

**2. The idea.** Within one step, write the attitude as the start-of-step attitude R_k followed by one extra
rotation (any rotation from R_k to R(t) can be written this way):

  R(t) = R_k exp([φ(t)]×),   φ(t_k) = 0

**φ is the rotation vector** of that extra rotation, the rotation accumulated since t_k:
- its direction is the rotation axis, in the body frame at t_k;
- its length θ = ‖φ‖ is the rotation angle;
- exp([φ]×) is the rotation by θ about φ/θ (Rodrigues, §2.1).

φ plays the role that ∫ ṗ dt plays for p:

| | p | R |
|---|---|---|
| exact | p_{k+1} = p_k + ∫ ṗ dt | R_{k+1} = R_k exp([φ_{k+1}]×),   φ_{k+1} = ∫ φ̇ dt |

So the question is: what is φ_{k+1}?

**The natural guess φ_{k+1} = ∫ ω dt is wrong** in general; it holds only if ω keeps a fixed direction over the
step. Example (computed): rotate at π/2 rad/s about body x for 1 s, then about body y for 1 s.
∫ ω dt = (90°, 90°, 0), i.e. 127° about (1, 1, 0)/√2. The actual result R_k exp([π/2 e_x]×) exp([π/2 e_y]×) is
120° about (1, 1, 1)/√3. Rotations don't commute, so rates can't simply be summed. Hence RK4 is applied to φ,
and it needs φ̇ (point 3), not ω.

φ is an ordinary 3-vector, so classical RK4 can integrate it; R is only ever updated through exp, so it stays on
SO(3). φ restarts at 0 every step.

**3. The ODE for φ (derivation; the identity and J_r are from [F], the steps are ours).**

[F] (their Exp(φ) is our exp([φ]×)), for a small increment δφ, to first order in δφ:

  exp([φ + δφ]×) ≈ exp([φ]×) exp([J_r(φ) δφ]×)

  J_r(φ) = I − a(θ)[φ]× + b(θ)[φ]×²,   a(θ) = (1 − cos θ)/θ²,   b(θ) = (θ − sin θ)/θ³,   θ = ‖φ‖

Step 1: over a short time dt, φ(t + dt) = φ + φ̇ dt, so with δφ = φ̇ dt:

  R(t + dt) = R_k exp([φ + φ̇ dt]×) ≈ R_k exp([φ]×) exp([J_r(φ) φ̇ dt]×) = R(t) exp([J_r(φ) φ̇ dt]×)

Here φ̇ dt is the small change of φ over dt (the δφ of [F]); it is not equated to φ̇ anywhere.

Step 2: turn "R after a small dt" into "the derivative of R". The function being differentiated is R, with the
definition of the derivative:

  Ṙ = lim_{dt→0} (R(t + dt) − R(t)) / dt

To subtract R(t), R(t + dt) from Step 1 must be written out. Let w = J_r(φ) φ̇ (a vector, fixed at time t, so
Step 1 reads R(t + dt) = R(t) exp([w dt]×)). Expand the exponential (its series):

  exp([w dt]×) = I + dt [w]× + ½ dt² [w]×² + … = I + dt [w]× + O(dt²)

so

  R(t + dt) = R(t) exp([w dt]×) = R(t) (I + dt [J_r(φ) φ̇]× + O(dt²))

  ⇒ R(t + dt) − R(t) = dt R(t) [J_r(φ) φ̇]× + O(dt²)

Divide by dt (this is where the dt goes; φ̇ dt is not replaced by φ̇):

  (R(t + dt) − R(t)) / dt = R(t) [J_r(φ) φ̇]× + O(dt)

and let dt → 0; the left side is the definition of Ṙ:

  Ṙ = R [J_r(φ) φ̇]×

Step 3: compare with the kinematics Ṙ = R [ω]× (point 0):

  R [J_r(φ) φ̇]× = R [ω]×

Multiply on the left by Rᵀ (R is orthogonal): [J_r(φ) φ̇]× = [ω]×. The map x ↦ [x]× is one-to-one, so:

  ω = J_r(φ) φ̇   ⇒   **φ̇ = J_r(φ)⁻¹ ω**

Check: J_r(0) = I, so φ̇ = ω at the start of the step. Away from φ = 0, φ̇ ≠ ω: this is the correction the
naive guess ∫ ω dt misses.

**4. The inverse.** J_r from [F], inverted numerically (3×3, `wp.inverse`). (J_r ≈ I for the small φ of one
step, so this is well conditioned.)

**5. Small-θ branch (own expansion, same pattern as Rodrigues in §2.1).** a and b are 0/0 at θ = 0, so for
θ < 10⁻²:

  a(θ) ≈ 1/2 − θ²/24 + θ⁴/720,   b(θ) ≈ 1/6 − θ²/120 + θ⁴/5040

(a is the same series as B in §2.1. b: θ − sin θ = θ³/6 − θ⁵/120 + θ⁷/5040, divided by θ³.)

**Implemented form above θ_s (2026-12-07, standard identity, not from [F]):** a is computed as
a(θ) = 2 (sin(θ/2) / θ)², using 1 − cos θ = 2 sin²(θ/2), the same line as B in `so3_exp` (§2.1): in float32,
1 − cos θ subtracts two nearly equal numbers just above θ_s and loses digits; the sine form has no subtraction.
b keeps (θ − sin θ)/θ³: it also loses some digits just above θ_s (≈ 0.4 % relative at θ = 10⁻², my estimate), but
its term b[φ]×² is ≈ 10⁻⁴ smaller than I there, so the effect on J_r is below float32 precision.
Implementation: `phi_dot(phi, omega)` in `codes/sim/rotational.py` returns J_r(φ)⁻¹ ω.

**6. Euler and RK4 on φ.**

| | p | R |
|---|---|---|
| Euler | p_k + Δt v_k | R_k exp([Δt ω_k]×) |
| RK4 | p_k + (Δt/6)(v₁ + 2v₂ + 2v₃ + v₄) | R_k exp([(Δt/6)(φ̇₁ + 2φ̇₂ + 2φ̇₃ + φ̇₄)]×) |

**Lie–Euler is Euler applied to the φ-ODE:** Euler uses only the slope at φ = 0, where φ̇ = J_r(0)⁻¹ω_k = ω_k.
That is why J_r never appeared before. RK4 also uses slopes at φ ≠ 0, where J_r ≠ I.

Notation: φ̇_i means φ̇ evaluated at the stage-i values; ω_i is the stage-i value of ω, an input here (from ω's
own RK4, see below).

**Computing φ̇_i** at stage i, given φ_i and ω_i:
1. θ_i = ‖φ_i‖
2. a, b: if θ_i < 10⁻², the Taylor branch (point 5); else a = (1 − cos θ_i)/θ_i², b = (θ_i − sin θ_i)/θ_i³
3. J_r(φ_i) = I − a [φ_i]× + b [φ_i]×²
4. φ̇_i = J_r(φ_i)⁻¹ ω_i

**Stages for R:**

| i | φ_i | R_i | φ̇_i |
|---|---|---|---|
| 1 | 0 | R_k | ω₁ (= ω_k) |
| 2 | ½Δt φ̇₁ | R_k exp([φ₂]×) | J_r(φ₂)⁻¹ ω₂ |
| 3 | ½Δt φ̇₂ | R_k exp([φ₃]×) | J_r(φ₃)⁻¹ ω₃ |
| 4 | Δt φ̇₃ | R_k exp([φ₄]×) | J_r(φ₄)⁻¹ ω₄ |

Each φ_i is a step from 0 using the previous slope, exactly like y_k + c_i Δt k_{i−1} in classical RK4
(c = 0, ½, ½, 1). These are Euler guesses, not exact values; the accuracy comes from the weighted average.
**Stage 2 is simply a half Lie–Euler step:** φ₂ = ½Δt ω_k, R₂ = R_k exp([½Δt ω_k]×). From stage 3 on,
J_r ≠ I.

**End of step:**

  φ_{k+1} = (Δt/6)(φ̇₁ + 2φ̇₂ + 2φ̇₃ + φ̇₄) = Δt φ̇_avg

  R_{k+1} = orthonormalise(R_k exp([φ_{k+1}]×))   (Gram–Schmidt, §2.1)

Every φ, inside the step and at the end, is "rate × time" with the rate held constant over that stretch:
φ_i = c_i Δt φ̇_{i−1} (c = 0, ½, ½, 1) for the stages, φ_{k+1} = Δt φ̇_avg at the end. Euler is the special
case φ̇_avg = ω_k.

**The other states.** p, v, ω use classical RK4, each with its own derivative: stage values
x_i = x_k + c_i Δt ẋ_{i−1}, end x_{k+1} = x_k + (Δt/6)(ẋ₁ + 2ẋ₂ + 2ẋ₃ + ẋ₄), with ṗ = v, v̇ from Module 3,
ω̇ from eq. 3. At every stage, air data, forces and moments are evaluated at (p_i, v_i, R_i, ω_i).

**7. Flags.**
- The Taylor branch is our own expansion (point 5).
- Controls u = (T, δ) are held constant over the step.
- External forces (cable, Newton): evaluated per stage or held over the step? Open; ties into the coupling scheme
  (professor's document pending, `PROJECT_PLAN.md` §8.0).
- The 4th-order accuracy is expected, not yet shown: check with the tumbling test (§2.5) once implemented.

---
---

# Part B: Translational dynamics

## Module 3: thrust and aerodynamics → force, velocity and position

(paper eqs. 7, 10, 11, 13, then eqs. 2 and 1 — run forwards. The inverse-only machinery of Steps 1–6, eqs. 14–23 —
f∥/f⊥ split, trajectory frame, solving for T and α — is **not needed**: T is an input and α is read from the state.)

### 3.1 Overview

> **⚠ Superseded in part (2026-12-02):** steps 2–4 below (paper eq. 7 directions + simplified polar), the constants
> list, §3.2 (data), most of §3.3 (assumptions) and the eq. 7 directions in §3.4 describe the **original plan**. The
> implemented aerodynamic force is the **full B&M model, §3.6** (FRD sandwich, needs ω and u, coefficients from the
> repo set). Steps 1 and 5–9 (air data, thrust, force sum, eq. 2, eq. 1) are as implemented. Kept for the record.

**Inputs**

- Control: T: thrust command, per aircraft. Clamped **inside the kernel** to T_sat = clamp(T, T_min, T_max), so no
  controller or policy can apply impossible thrust; the raw command is kept, so commanded vs. applied can be logged.
  T_min = 0 for now (a tractor propeller can't push backwards; some airframes, e.g. reversible-pitch propellers, can,
  hence a parameter), T_max = 10⁶ N placeholder (unsourced, C.4 issue 2).
- States: p_k^W, v_k^W (integrated here)
- Inputs from other modules: R_k (from Module 2; fixed dummy values while Module 3 is built alone)
- Environment: w^W, per aircraft (zero for now); enters through the air data block (§0.2)
- External force: f_ext^W, per aircraft, an input slot (zero for now, §3.3; later from the cable)
- From the shared air data block (§0.2): V_a, α, β, q̄
- **Since §3.6:** also ω^B (state, rate terms) and the saturated deflections u_sat (input, clamped in the kernel)

**Constants inside**

- Lift / drag / side force: ~~C_Lα, C_D0, k, C_Yβ (§3.2)~~ → the `ForceCoeffs` struct (B&M, §3.6)
- ρ, S   (§1.2.3), ε   (as in Module 1)
- m = 11 kg (repo Aerosonde, placeholder); g = 9.81 m/s², g^W = −g e₃^W (z-up world, paper Sec. II)
- Δt — integration time step (same as Module 2)

**Inside, in order**

1. Air data: from the shared block (§0.2), computed once at the start of the step
2. Aerodynamic directions, eq. 7:

   e_D^B = − e_a^B,   e_L^B = ( n^B − (n^B·e_a^B) e_a^B ) / ‖ n^B − (n^B·e_a^B) e_a^B ‖,   e_Y^B = e_a^B × e_L^B   (7)

   (lift ⟂ airflow, in the plane of airflow and wing normal; at β = 0, e_Y points to the aircraft's right.
   With the regularised ẽ_a, replace e_a by ẽ_a — paper after eq. 7.)

3. Force coefficients (simplified polar, paper Sec. III-C / App. III eqs. 44–46, plus one side-force term):

   C_L = C_Lα α,   C_D = C_D0 + k C_L²,   C_Y = C_Yβ β

4. Aerodynamic force, eq. 10:

   F_aero^B = q S ( C_D e_D^B + C_L e_L^B + C_Y e_Y^B )   (10)

5. Thrust, eq. 13 (tractor propeller):

   F_prop^B = T_sat u_t^B,   u_t^B = c^B = e₁^B   (13)

6. Map to world and add the external force (eq. 11 and the force terms of eq. 2):

   F^W = R ( F_prop^B + F_aero^B ) + f_ext^W

   (the two body-frame forces are added first and rotated once; f_ext is already in world coordinates. Gravity is
   kept out of F^W and added as an acceleration in step 7, as in the paper.)

7. Translational dynamics, eq. 2:

   m v̇^W = m g^W + R ( F_prop^B + F_aero^B ) + f_ext^W   (2)

   solved for the acceleration:

   v̇^W = g^W + F^W / m

8. Position kinematics, eq. 1:

   ṗ^W = v^W   (1)

9. Loop: from (p_k, v_k, R_k) → v̇_k (step 7), ṗ_k = v_k (step 8) → integrate → (p_{k+1}, v_{k+1}) → next step.

**Discretisation** — forward (explicit) Euler, same decision as Module 2 (**superseded 2026-12-07: RK4, §2.6**):

   v_{k+1}^W = v_k^W + Δt · v̇_k^W
   p_{k+1}^W = p_k^W + Δt · v_k^W

**Output**

- v̇_k^W — CoM acceleration (exact, from eq. 2 — not a finite difference; logging/debugging)
- v_{k+1}^W, p_{k+1}^W — velocity and position at the next step (v fed back to Modules 1 and 3)
- (intermediate, for logging/debugging: F^W, C_L, C_D, C_Y, F_aero^B, F_prop^B)

**Open items touching this module:** ~~model fidelity (simplified polar vs B&M)~~ resolved: full B&M (§3.6);
~~C_Yβ sign convention~~ resolved by the sandwich; T_max unsourced (placeholder 10⁶ N); not yet validated (glide
test C first, `PROJECT_PLAN.md` §7.1b).

**Implementation check (Warp):** no red flags. Per-aircraft vector algebra (mat33·vec3, clamp) and two axpy updates.
(The eq. 7 normalisation guard is no longer needed: B&M's directions use only cos α, sin α.) Low-airspeed case
handled by the ε regularisation; σ overflow handled (§3.6).

### 3.2 Data to source (4 constants + thrust limit + mass)

> **Superseded (2026-12-02):** the force coefficients now come from the repo Aerosonde set for the B&M model (§3.6);
> m = 11 kg (repo). Still open: T_max (placeholder 10⁶ N).

- C_Lα — lift-curve slope [1/rad]
- C_D0 — zero-lift drag
- k — induced-drag factor, k = 1/(π e AR)   (eq. 45; AR = b²/S, e = Oswald efficiency)
- C_Yβ — side force due to sideslip [1/rad]
- T_max — maximum thrust (companion to the control input, like the deflection limits)
- m — mass. Paper: 2 kg (Sec. V example), 3 kg (Table IV Class A). Must match the airframe.
- g — 9.81 m/s² (standard constant, not airframe data)

Paper values (lift/drag only):

| | C_Lα | C_D0 | k (from e, AR) |
|---|---|---|---|
| Sec. V example | 4.3 | 0.035 | 1/(π·0.8·5.6) ≈ 0.0711 |
| Table IV Class A | 4.35 | 0.035 | 0.0708 |

C_Yβ is not in the paper → B&M. T_max not in the paper.
All of these must match the airframe chosen for Modules 1–2.

~~[ ] sourced from: ______~~ Moot since §3.6: repo Aerosonde set (Part C).

~~**Convention note (my derivation — to check):** e_Y = e_a × e_L points to the aircraft's right at β = 0
(forward × up = right), i.e. the same direction as FRD's y-axis — so B&M's C_Yβ may carry over without a sign flip.~~
Moot since §3.6: C_Yβ is used in FRD via the sandwich (§1.3b).

### 3.3 Modelling assumptions

> **Status (2026-12-02):** with the full B&M model (§3.6), the first three assumptions below are **no longer made**
> (control-surface terms C_Lδe, C_Dδe, C_Yδa, C_Yδr; rate terms C_Lq, C_Dq, C_Yp, C_Yr; stall blending eqs. 4.9–4.10)
> and the discussion item is resolved. Still true: f_ext = 0 for now. Remaining fidelity questions: B&M's model is
> itself quasi-steady and fitted (no unsteady aerodynamics, propwash, ground effect); validity limits are not yet
> enforced or flagged (only the low-airspeed flag exists). **Decision (2026-12-03):** this fidelity is enough for
> now (a large step up from the simplified polar); not raised with the professor. Also noted, my observation, not
> checked: eq. 4.11 builds drag from the linear C_L, a pre-stall form, so drag at very high α is extrapolated.

- **Control surfaces have negligible effect on lift and drag** — C_L, C_D, C_Y independent of u (same as the paper's
  Step 5). (Paper eq. 10 allows dependence on u in general.)
- **Rate terms dropped from the force coefficients** (e.g. B&M's C_Yp, C_Yr) — small.
- **Linear, pre-stall polar** — valid up to α ≈ 8°–12° (paper App. III). Beyond stall it over-predicts lift.
  Note: the paper's own Sec. V example reports α ≈ 16°, beyond this stated range.
- **f_ext^W = 0** for now — later from the cable.
- [x] (resolved 2026-12-02, §3.6) **Discussion to have:** move to B&M's fuller force model (stall blending of C_L, pitch-rate terms C_Lq, C_Dq,
  control terms C_Lδe, C_Dδe, full C_Y)?

> ⚠ **FLAG — these simplifications are a starting point, probably NOT acceptable for the final simulator.**
> In a *controller*, an approximate model can be tolerable because feedback corrects the error (though still
> risky). In the *simulator* the model IS the ground truth — there is no feedback to correct it. With RL this is
> critical: the policy will exploit every model error it can find. Example: the linear C_L = C_Lα α never stalls, so
> lift keeps growing with α — an RL agent would learn to fly at huge α, which is impossible in reality.
> The final simulator needs at least: stall behaviour, control-surface effects on forces, and validity limits
> enforced or flagged.

### 3.4 Variables

- **New control input:** T (thrust command; saturated to T_sat ∈ [T_min, T_max] inside the kernel).
- ~~**Aerodynamic directions** e_D, e_L, e_Y (eq. 7)~~ — not used since §3.6 (B&M directions from α).
- **New control input since §3.6:** u = (δ_a, δ_e, δ_r) (shared with Module 1).
- **States (need initial conditions):** v^W → v₀, R → R₀ (listed in §1.4); **new: p^W — CoM position, world frame → p₀.**
  v and p are integrated in this module; R comes from Module 2.
- Note: p is not used by any force yet (w uniform, f_ext = 0); it will be once the wind is a field w(t, p) or the
  cable is attached.

### 3.5 Implementation status

**Code layout (updated 2026-12-07).** Modules follow the notes file by file; physics files contain only
`@wp.func`s that take and return one aircraft's value types.

- **`codes/control/` (added 2026-12-15, outside the simulator, NumPy/scipy):** `inverse_map.py` (paper Sec. III: `trajectory_frame`
  steps 0–3, `solve_alpha_thrust` step 6 eq. 29 with scipy `find_root`, `attitude` step 4, `body_rates` step 7, `required_moment`
  step 8, `surfaces` step 9 with the FRD sandwich, `feasibility` + `intervals` flags/report, `inverse_map` the chain,
  `make_flyable` hold + clip); `coefficients.py` (`simulator_curves`: NumPy copies of `lift_coeff`, `drag_coeff`, checked
  against Warp to 7e-6). Used by test "I" in `main.py`. Details: `PROJECT_PLAN.md` §8.0 item 5b.
- `codes/sim/air_data.py`: `air_data` (§0.2).
- `codes/sim/translational.py` (Module 3): `translational_dynamics` (eqs. 13, 11, 2, 1; returns the **derivatives**
  (ṗ, v̇), does not integrate; T clamped inside), `lift_coeff` (eqs. 4.9–4.10), `drag_coeff` (eq. 4.11) and
  `aero_force` (eqs. 4.19, 4.18 via the FRD sandwich), §3.6.
- `codes/sim/rotational.py` (Modules 1–2): `aero_torque` (§1.3b–c), `rotational_dynamics` (eq. 3 → ω̇), `so3_exp`,
  `orthonormalise` (§2.1), `phi_dot(phi, omega)` = J_r(φ)⁻¹ω (§2.6).
- `codes/sim/params.py`: `MomentCoeffs`, `ForceCoeffs` (`@wp.struct`, FRD numbers as printed), `AEROSONDE_FRD` (one
  dict, repo values; since 2026-12-07 also m, J_x, J_y, J_z, J_xz and the DUMMY limits, C.4c),
  `coeffs_from_dict(struct_type, values)`, `inertia_FLU(values)` (I_B = T J_FRD Tᵀ).
- `codes/sim/carrier_kernel.py`: the carrier kernel `carrier_step` (renamed 2026-12-12 from `kernels.py` / `step`), per-aircraft order as in §0.1. **The carriers' integrator (RK4 since 2026-12-07) lives only here** (the load's, same scheme, in `sim/load.py`), plus the
  `derivatives` func (the right-hand side, called once per stage).
  Kernel arguments, in order: state p, v, R, ω; inputs T, u, f_ext, w; recording p_hist, v_hist, R_hist, omega_hist
  (n_steps + 1 samples); diagnostics acc_hist, omega_dot_hist, alpha_hist, beta_hist, V_a_hist (n_steps samples,
  index k = values at state x_k from RK4 stage 1; α, β, V_a from one extra `air_data` call, PROJECT_PLAN §7.1
  optimisation candidates), low_airspeed (set if any of the 4 stages has V_a < ε); done (per environment, read only;
  set by the crash kernel, §0.4); scalars k, dt, g, m, T_min, T_max, ρ, ε; I_B, I_B⁻¹; moment_coeffs, force_coeffs;
  delta_max. **Freeze block (2026-12-08):** if done[e] = 1, the thread copies p, R into p_hist, R_hist at k + 1, writes
  NaN to v_hist, omega_hist (k + 1) and to the diagnostics (k), and returns without integrating.
- `codes/sim/load.py` (§0.7, 2026-12-12): `load_derivatives`, struct `Load` (state, cable forces, constants, histories), kernel
  `load_step` (RK4, one thread per environment), `make_load` (fills the struct; host side). `LOAD_BOX`, `inertia_box` in
  `params.py`.
- `codes/sim/cables.py` (`CABLE_SIMULATION_NOTES.md` §12d, §13): host side `build_cables` and the class `CableSim` (build,
  start-up, CUDA graph, `step(k)`, `shape()` for the replay); GPU side struct `Cables`, kernels `update_ends` (new ends, moving
  origin), `move_holders` (per substep, cubic path), `read_forces` (λ + damping, pull only), `correct_velocities`; funcs `cubic`,
  `anchor_velocity`, `joint_force`, `pull_only`. `CABLE` in `params.py`. The cables write the carriers' `f_ext` directly.
- **Order per step in `main.py` with a load:** `carrier_step` → `load_step` → `cables.step(k)` → `check_collisions(k + 1)`.
- `codes/sim/collisions.py` (§0.4): `build_collision_model` (Newton model: one kinematic body per aircraft with the
  `AIRCRAFT_PARTS` boxes, one world per environment, shared ground plane, gap = d_warn; tables body_of, env_of,
  air_of), `sync_poses_kernel` (p, R → Newton body_q), `record_contact` and `crash_kernel` (d per contact, crash /
  near-miss records). `AIRCRAFT_PARTS` (boxes: centre, half-extents, body FLU) is in `params.py`.
- `codes/visualization/` (plots, meshes, Rerun replay: PROJECT_PLAN §9.8) and `codes/benchmarks/time_collisions.py`
  (runtime of the collision check, `WARP_NOTES.md` §8).
- `codes/main.py`: the run script: host-side arrays (inputs and test cases), launch loop, low-airspeed warning;
  switch `TEST = "A" | … | "H"` for the initial conditions (C glide, D thrust levels, E banking, F elevator/rudder, G load on
  cables in straight flight, H the same with climb and bank,
  PROJECT_PLAN §7.1b); inputs as host-side schedules `T_sched` (n_steps, N) and `u_sched` (n_steps, N, 3), uploaded
  to the GPU arrays T, u in the launch loop only when a row changes; ρ = 0 switches aerodynamics off; collision detection (`check_collisions(k_state)`: before the
  loop with 0, after each step with k + 1) and the end-of-run crash / near-miss summary (since 2026-12-10; replaces
  the old z < 0 ground warning); plot loop over `plot_ids` = (env, aircraft) pairs, one set of figures each, crash
  markings by `plotting.mark_crash`; replay over `replay_ids`. **Since 2026-12-07:** all
  aircraft parameters (m, I_B, δ_max, T_min, T_max) come from one variable `airframe = AEROSONDE_FRD` (dict swap =
  airframe swap); I_B is built by `inertia_FLU` (`params.py`) from B&M's FRD J's with T = diag(1, −1, −1), identical
  to the earlier hand-typed matrix. Outside the dict: g, ρ = 1.2682, ε = 1 m/s, Δt. The old Euler validation block
  was removed (it checked Euler-specific errors); proper tests to come (`PROJECT_PLAN.md` §8.0, items 3–4).

- `codes/plotting.py` (host side, numpy + matplotlib, kinematics only, no aero model): `euler_zyx` (ZYX angles of R in
  FLU, pitch + = nose down, yaw + = nose left; warns near gimbal lock |R₃₁| > 0.999), `flight_path` (‖v‖, γ, χ),
  `energy` (kinetic, rotational, potential, total), `_panels` (stacked panels vs. time) and `plot_translation`,
  `plot_rotation`, `plot_flight`, `plot_inputs`, `plot_energy`, `plot_trajectory_3d` (equal ranges on x, y, z: a
  cube centred on the data; `set_aspect("equal")` collapses the box when one range is 0). Plot list: PROJECT_PLAN
  §7.1b.

Restructuring check: after moving the code into `sim/`, the validation output was identical to before.

Built in stages, each validated before the next:

- **Stage 1 (gravity only), validated 2026-12-01.** Three trajectories compared at every step: A = exact solution,
  B = the same Euler recursion in numpy float64, C = the Warp kernel (float32). B − A matches the derived Euler error
  p_k = p(t_k) + ½ g Δt t_k e₃ to ~10⁻¹² m (velocity exact); C − B is float32 round-off, 1.7–2.6 mm over 10 s
  (Δt = 0.01).
- **Stage 2 (full eq. 2 with thrust, F_aero = 0, f_ext = 0, R and T fixed per aircraft), validated 2026-12-01.**
  Constant acceleration a = −g e₃ + (T_sat/m) R e₁; derived Euler error generalises to p_k = p(t_k) − ½ Δt t_k a.
  Four cases: hover (nose up, T = m g → a = 0), 30° nose-up with 50 N, T = −50 N (lower clamp → free fall,
  identical to stage 1), T = 2·10⁶ N (upper clamp → T_max). B − A matched the prediction to 1.7·10⁻⁸ m; C − B was
  float32 round-off (12 mm for hover, 16.7 m out of 4.5·10⁶ m for the T_max case; linear accumulation, see
  `PROJECT_PLAN.md` §7.1).
- **Air data block (§0.2) added**, with wind input and the low-airspeed flag (flag tested with ε = 100 m/s).
- **Stage 3 (aerodynamic force), implemented 2026-12-02:** full B&M model, §3.6. Wiring checked with ρ = 0
  (bit-identical); not yet validated with air on (glide test C next, `PROJECT_PLAN.md` §7.1b).
- The A/B/C checks above were run without aerodynamics; with air on they no longer apply (rerun with ρ = 0).
- Dummy inputs in `main.py` (T, u, f_ext, w) stand in for a controller, the cable model and a wind model; R_np is
  now the initial attitude R₀ (R is state since Module 2). The validation section will move to a test file.

### 3.6 Stage 3: B&M aerodynamic force model (agreed 2026-12-02)

**Decision:** full B&M force model ("all in"), with B&M's own force directions (coefficients and directions come
as a pair: stability-frame lift/drag, body-axis side force). This replaces the simplified polar of §3.1 steps 2–4
and addresses most of the §3.3 FLAG (stall, control-surface and pitch-rate effects). It coincides with the paper's
eq. 7 directions at β = 0 (paper's "Remark (Lift definition)").

**Source:** B&M §4.2.2, eqs. 4.6–4.11 and the summary eqs. 4.18–4.19 (aerodynamic part only; gravity and propulsion
are handled elsewhere in our model).

**Lift with stall (eq. 4.9):** C_L(α) = (1 − σ(α)) (C_L0 + C_Lα α) + σ(α) · 2 sign(α) sin²α cos α
(linear lift blended into flat-plate lift, eq. 4.8).

**Blending function (eq. 4.10):** with a = e^(−M(α−α₀)), b = e^(M(α+α₀)):
σ(α) = (1 + a + b) / ((1 + a)(1 + b)). σ ≈ 0 for |α| < α₀ (linear), σ ≈ 1 beyond (stalled).

**Implemented form of σ (our rewrite, derived 2026-12-02, checked together):**
1. (1 + a)(1 + b) = 1 + a + b + ab, so the numerator is the denominator minus ab;
2. σ = 1 − ab / ((1 + a)(1 + b));
3. ab = e^(−Mα + Mα₀) e^(Mα + Mα₀) = e^(2Mα₀), independent of α.

So **σ = 1 − e^(2Mα₀) / ((1 + a)(1 + b))**. Identical to eq. 4.10. The denominator is always > 1, since a, b > 0
(exponentials), so the division is always defined. **Why:** with M = 50, a or b overflow float32 at large |α| (e.g.
e^(124) at α = 2 rad; float32 max ≈ e^(88)), and the original form gives inf/inf = NaN; the rewrite gives
const/inf = 0, so σ = 1, the correct limit. e^(2Mα₀) = e^(47) ≈ 2.6·10²⁰ fits in float32.

**Lift slope estimate (unnumbered, between eqs. 4.10 and 4.11):** C_Lα ≈ π AR / (1 + √(1 + (AR/2)²)), AR = b²/S.
Not used in the model (the repo gives C_Lα); **sanity check only**: AR ≈ 15.2 gives 5.51 vs the repo's 5.61 ✓.

**Quadratic drag (eq. 4.11):** C_D(α) = C_Dp + (C_L0 + C_Lα α)² / (π e AR).

**Totals (eqs. 4.6–4.7, as coefficients):**
C_L,tot = C_L(α) + C_Lq (c̄/2V) q + C_Lδe δ_e,  C_D,tot = C_D(α) + C_Dq (c̄/2V) q + C_Dδe δ_e,
C_Y,tot = C_Y0 + C_Yβ β + C_Yp (b/2V) p + C_Yr (b/2V) r + C_Yδa δ_a + C_Yδr δ_r (eq. 4.14 / the f_y row of 4.18).
V = max(V_a, ε) in the rate terms, as in Module 1.

**Our FLU form (the paper's eq. 10 structure with B&M's directions):**
F_aero^B = q̄ S ( C_D,tot e_D + C_L,tot e_L + C_Y,tot e_y ),  with, in FLU body axes,
e_D = (−cos α, 0, sin α) (drag: against the airflow, in the symmetry plane), e_L = (sin α, 0, cos α) (lift:
perpendicular, "up"), e_y = (0, 1, 0) (side force along body y, left).
Check against eqs. 4.18–4.19: x = −C_D cos α + C_L sin α = C_X ✓; z = C_D sin α + C_L cos α = −C_Z ✓ (z flips).
The three direction vectors are the only FLU-specific geometry.

**Implementation: the FRD sandwich (§1.3b), not the coefficient flips.** The code computes B&M's f_FRD verbatim from
eqs. 4.18–4.19 (C_X, C_Y, C_Z with C_L(α), C_D(α) from 4.9–4.11) with ω_FRD = (p, −q, −r) and the printed numbers,
then F_aero^B = (f_x, −f_y, −f_z). The FLU form and flip table below are the equivalent explanation and a cross-check.

**FRD → FLU (same rule as §1.3b: a term flips if exactly one of (its axis, its variable) flips):**

| Coefficient | Flips? | Why |
|---|---|---|
| C_L0, C_Lα, C_Lδe, C_Dp, C_Dδe, M, α₀, e | no | lift and drag are physical magnitudes; α, δ_e don't flip |
| C_Lq, C_Dq | yes | q flips |
| C_Y0, C_Yβ, C_Yp, C_Yδa, C_Yδr | yes | the y axis flips |
| C_Yr | no | the axis and r both flip |

**Values (repo set; the code uses the FRD numbers as printed; the FLU column is the equivalent set, a cross-check;
source as in Part C.4b):**

| | FRD (repo, used) | FLU (equivalent) |
|---|---|---|
| C_L0, C_Lα | 0.23, 5.61 | same |
| C_Lq | 7.95 | −7.95 |
| C_Lδe | 0.13 | same |
| C_Dp, C_Dδe | 0.043, 0.0135 | same |
| C_Dq | 0 | 0 |
| M, α₀, e | 50, 0.47 rad, 0.9 | same |
| C_Y0, C_Yp, C_Yr | 0, 0, 0 | 0, 0, 0 |
| C_Yβ | −0.98 | +0.98 |
| C_Yδa, C_Yδr | 0.075, 0.19 | −0.075, −0.19 |

Sanity check (my reasoning): β > 0 means moving right (air from the right); the side force should oppose the
sideslip, i.e. push left, which is +y in FLU: C_Yβ = +0.98 ✓.

(Not used: the repo's C_D0, C_Dα (linear drag model, eq. 4.13) and the table's "ε = 0.16", which appears in no
equation of the force model.)

**Warp check:** σ rewrite as above (no NaN); `wp.sign(0) = 0`, so the flat-plate term vanishes at α = 0 ✓; a few
exp, sin, cos per aircraft; no arrays inside.

**Implementation status (2026-12-02):** `codes/sim/translational.py`: `lift_coeff` (eqs. 4.9–4.10, safe σ; tested
on α ∈ [−178°, 178°] against the original formula in float64: max difference 7·10⁻⁶, no NaN), `drag_coeff`
(eq. 4.11, AR = b²/S computed in place) and `aero_force(alpha, beta, V_a, qbar, omega_B, u, c, eps)` (sandwich:
ω → FRD, eqs. 4.19 and 4.18 verbatim, F = (f_x, −f_y, −f_z)). `codes/sim/params.py`: `ForceCoeffs` holds the
printed FRD numbers; `coeffs_from_dict(struct_type, values)` fills any coefficient struct from `AEROSONDE_FRD`
unchanged (KeyError if a field is missing). The kernel calls `aero_force` after the u clamp, with the same `u_sat`
as `aero_torque`. Checks: with ρ = 0, test B is bit-identical to the no-air run (wiring OK); with air on, the
aircraft feel lift and drag (the free-fall/constant-thrust references no longer apply). **Not yet validated
numerically or physically** (tests parked, `PROJECT_PLAN.md` §7.1b).

FLU convention trap met while building R for the tests: in FLU, a positive rotation about body y (s, left) pitches
the nose **down**, so "nose up by θ" is R = R_y(−θ), with R e₁ = (cos θ, 0, sin θ). Build test attitudes from
their columns (c, s, n in world) and check R e₁, rather than trusting an angle.

---
---

# Part C: Parameter data — Aerosonde UAV (sourcing status, 2026-11-30)

Covers the "[ ] sourced from: ______" blanks in §1.2.1, §1.2.2, §1.2.3, §2.2 and §3.2.

> **Status (2026-12-02):** the **repo set is in use as the working placeholder** (C.4b for moments, §3.6 for forces,
> §2.2 for I_B, m = 11 kg, ρ = 1.2682); formal adoption (C.3) still pending. FRD → FLU is handled by the FRD sandwich
> (§1.3b), so the printed numbers are used unchanged (I_xz's FLU sign: §2.2). C.4 issues 1, 4 and 5 are resolved
> (see there); issues 2 (δ_max, T_max), 3 (airframe vs. paper) and 6 (verify printed page) remain. The "Used in"
> column of C.2 reflects 2026-11-30 and is outdated: all force rate/control terms and the stall parameters are now used.

## C.1 Sources found

1. **Beard & McLain, *Small Unmanned Aircraft: Theory and Practice* (2012), Appendix E, Table E.2, p. 276** —
   PDF in the project root (`dokumen.pub_small-unmanned-aircraft-theory-and-practice-course-booknbsped-9781400840601.pdf`).
   The PDF's text extraction scrambles the table columns; the values below were rebuilt from the value order and
   cross-checked against recall. **[ ] Verify once against the printed page.**
2. **The book's companion simulator code**, `mavsim_python/parameters/aerosonde_parameters.py` in
   https://github.com/randybeard/mavsim_public (now shown as `byu-magicc/mavsim_public`, branch `main`; read
   2026-11-30). Raw file:
   https://raw.githubusercontent.com/randybeard/mavsim_public/main/mavsim_python/parameters/aerosonde_parameters.py
   The file gives no provenance for its values and does not say they replace the book's.

## C.2 The two sets side by side (FRD, B&M convention — NOT yet converted to our FLU)

| Quantity | Book (2012, Table E.2) | Repository (mavsim_public) | Used in |
|---|---|---|---|
| m [kg] | 13.5 | **11** | §3.2 |
| J_x, J_y, J_z, J_xz [kg·m²] | 0.8244, 1.135, 1.759, 0.1204 | same | §2.2 |
| S [m²], b [m], c̄ [m] | 0.55, 2.8956, 0.18994 | same | §1.2.2, §1.2.3 |
| ρ [kg/m³] | 1.2682 | same | §1.2.3 |
| e (Oswald) | 0.9 | same | §3.2 (k) |
| C_L0 | 0.28 | 0.23 | §3 (see issue 1) |
| C_D0 | 0.03 | 0.0424 | §3.2 |
| C_m0 | −0.02338 | **0.0135** | §1.2.2 |
| C_Lα | 3.45 | **5.61** | §3.2 |
| C_Dα | 0.30 | 0.132 | not used (simplified polar) |
| C_mα | −0.38 | **−2.74** | §1.2.2 |
| C_Lq / C_Dq | 0 / 0 | 7.95 / 0 | not used (§3.3) |
| C_mq | −3.6 | **−38.21** | §1.2.2 |
| C_Lδe / C_Dδe | −0.36 / 0 | 0.13 / 0.0135 | not used (§3.3) |
| C_mδe | −0.5 | −0.99 | §1.2.1 |
| M, α0, ε (stall blending) | 50, 0.4712, 0.1592 | 50, 0.47, 0.16 | not used (§3.3 discussion) |
| C_Dp | 0.0437 | 0.043 | not used |
| C_Y0, C_ℓ0, C_n0 | 0, 0, 0 | 0, 0, 0 | §1.2.2 |
| C_Yβ | −0.98 | −0.98 | §3.2 |
| C_ℓβ / C_nβ | −0.12 / 0.25 | −0.13 / 0.073 | §1.2.2 |
| C_ℓp / C_np | −0.26 / 0.022 | −0.51 / 0.069 | §1.2.2 |
| C_ℓr / C_nr | 0.14 / −0.35 | 0.25 / −0.095 | §1.2.2 |
| C_Yp / C_Yr | 0 / 0 | 0 / 0 | not used (§3.3) |
| C_ℓδa / C_nδa | 0.08 / 0.06 | 0.17 / **−0.011** (sign flipped) | §1.2.1 |
| C_ℓδr / C_nδr | 0.105 / −0.032 | 0.0024 / −0.069 | §1.2.1 |
| C_Yδa / C_Yδr | 0 / −0.17 | 0.075 / **0.19** (sign flipped) | not used (§3.3) |
| Propulsion | S_prop = 0.2027 m², k_motor = 80, k_Tp = 0, k_Ω = 0, C_prop = 1.0 | motor + propeller model: D_prop = 20 in, KV = 145 RPM/V, R_motor = 0.042 Ω, i0 = 1.5 A, 12 cells (V_max = 3.7·12 V), C_T0..2, C_Q0..2 fits | not used (T is a direct input) |

Derived (my calculation): AR = b²/S ≈ 15.2 → k = 1/(π e AR) ≈ 0.023 (same for both sets).

The two sets describe noticeably different aircraft: pitch stiffness 7× higher, pitch damping 10× higher, two
control derivatives with flipped sign.

## C.3 Recommendation (pending adoption)

**Use the repository set**: it is the authors' current simulator, and it is more physically plausible — e.g. the
textbook finite-wing lift slope 2π AR/(AR + 2) ≈ 5.5 /rad for AR ≈ 15.2 (my calculation) matches the repository's
C_Lα = 5.61; the book's 3.45 is unusually low. Caveat: no stated provenance in the file.
**[ ] Decision: adopt the repository set?**

## C.4 Issues raised

1. **Module 3 has no C_L0.** Our polar is C_L = C_Lα α (paper's simplified form), but the Aerosonde is cambered:
   C_L0 = 0.23 (repo) / 0.28 (book). Dropping it shifts trim α by C_L0/C_Lα ≈ 2.3° (repo) / 4.6° (book) (my
   calculation). Module 3 should probably become C_L = C_L0 + C_Lα α (and C_D = C_D0 + k C_L² consistent with it).
   **Resolved 2026-12-02:** the B&M model (§3.6) includes C_L0.
2. **Missing from both sources:**
   - **Deflection limits** δ_a,max, δ_e,max, δ_r,max — not in the table nor the repo parameter file
     (`control_parameters.py` holds only zero placeholders). [ ] Source elsewhere.
   - **T_max** — B&M model thrust through a motor/propeller model instead. Could be derived from it (repo motor +
     prop fit, at V_max), or taken from elsewhere; our T is a direct input. [ ] Separate discussion.
3. **Airframe mismatch with the paper.** Aerosonde: ~11–13.5 kg, b ≈ 2.9 m, S = 0.55 m². Paper Sec. V: 2 kg,
   S = 0.25 m² (Class A: 3 kg, 0.80 m²). Fine for open-loop sanity tests. For reproducing the paper's validation
   example later, mixing the paper's translational numbers with Aerosonde moment numbers would be inconsistent —
   ties into the parked "airframe choice" (PROJECT_PLAN §7.1).
4. **Unused terms available.** Both sets include force rate/control terms (C_Lq, C_Lδe, C_Dδe, C_Yδa, C_Yδr …) and
   stall-blending parameters (M, α0, ε) — exactly what the §3.3 fidelity FLAG asks for later. **Resolved
   2026-12-02:** all used by the B&M force model (§3.6), except the table's ε (in no equation).
5. **FRD → FLU conversion** — **resolved 2026-12-02 by the FRD sandwich (§1.3b)**; the rule below remains the
   explanation (and is on the professor list). Original text:
   C_m, C_n rows flip sign (paper footnote 2), I_xz flips sign (§2.2, my derivation), and the signs of the rates
   (p, q, r) and the deflections (δ_a, δ_e, δ_r) must be checked against B&M's definitions.
   **α and β need no flip** (derived 2026-12-01, §0.2): B&M's definitions coincide with the paper's eqs. 8–9.
   Candidate general rule (our statement, to verify item by item): FLU = FRD with y and z reversed, so quantities
   about or along x keep their sign (p, C_ℓ) and those about or along y or z flip (q, r, C_m, C_n); products such as
   I_xz flip when they contain exactly one of y or z.
6. **Book table extraction** — see C.1: verify the printed page once.

## C.4b Values used in the code for Module 1 (2026-12-02, placeholder; force values in §3.6)

**Source:** the repository set (working candidate, C.3), `mavsim_python/parameters/aerosonde_parameters.py` in
https://github.com/randybeard/mavsim_public (shown as `byu-magicc/mavsim_public`, branch `main`); raw file:
https://raw.githubusercontent.com/randybeard/mavsim_public/main/mavsim_python/parameters/aerosonde_parameters.py
(values as read 2026-11-30, table C.2). The code stores the **FRD numbers as printed** and uses them unchanged via
the FRD sandwich (§1.3b). The FLU column below is the **equivalent** set (what the coefficient flips would give),
kept as a cross-check, not used by the code.

| Coefficient | FRD (repo, used) | FLU (equivalent) | flipped? |
|---|---|---|---|
| C_ℓ0, C_ℓβ, C_ℓp | 0, −0.13, −0.51 | 0, −0.13, −0.51 | no |
| C_ℓr | 0.25 | −0.25 | yes |
| C_ℓδa, C_ℓδr | 0.17, 0.0024 | 0.17, 0.0024 | no |
| C_m0, C_mα | 0.0135, −2.74 | −0.0135, +2.74 | yes |
| C_mq | −38.21 | −38.21 | no |
| C_mδe | −0.99 | +0.99 | yes |
| C_n0, C_nβ, C_np | 0, 0.073, 0.069 | 0, −0.073, −0.069 | yes |
| C_nr | −0.095 | −0.095 | no |
| C_nδa, C_nδr | −0.011, −0.069 | +0.011, +0.069 | yes |
| b, c̄, S | 2.8956 m, 0.18994 m, 0.55 m² | same | no (geometry) |

**Physical sanity checks of the converted signs (my reasoning):** in FLU a positive pitching moment is nose-down, so
C_mα = +2.74 means nose-up α produces a nose-down moment: statically stable, as it should be. A positive FLU yaw
moment is nose-left; β > 0 means air coming from the right, and a stable aircraft yaws its nose into it (to the
right), i.e. a negative moment: C_nβ = −0.073 ✓. Damping terms C_ℓp, C_mq, C_nr stay negative: each rate produces a
moment opposing itself ✓.

## C.4c ⚠ DUMMY PLACEHOLDERS: not real numbers (listed 2026-12-07)

These values are **invented**, with no source, only so that the code runs (the clamps need a value). They live in
the airframe dict `AEROSONDE_FRD` (`codes/sim/params.py`) under a "DUMMY PLACEHOLDERS" comment. **Replace before any
result is trusted.** To source: `PROJECT_PLAN.md` §8.0, agenda item 8.

| Value | Dummy | Used for | Where a real value could come from |
|---|---|---|---|
| δ_a,max, δ_e,max, δ_r,max | 0.5 rad each | clamp of u (Module 1 and 3 control terms) | airframe data / benchmark (C.4 issue 2); typical ±20–30° |
| T_min | 0 N | thrust clamp (no reverse thrust: physically sensible, but not sourced) | airframe / propulsion data |
| T_max | 10⁶ N | thrust clamp (effectively no upper limit) | motor + propeller data (C.4 issue 2) |

Not dummies, for contrast: m, J_x, J_y, J_z, J_xz and all aerodynamic coefficients/geometry are **real, sourced**
numbers (B&M / mavsim Aerosonde), only the airframe choice is provisional (C.3, issue 3). ε = 1 m/s is a numerical
placeholder (§0.2), not an aircraft number, and stays outside the dict.

## C.5 Next step (agreed 2026-11-30) — mostly done by 2026-12-02

Done: Modules 1–3 as Warp kernels with parameters from the repo set (`params.py`), FRD → FLU via the sandwich, C_L0
included, air data / exp map / Taylor branch / renormalisation / free fall checked. **Next: the glide test C**
(`PROJECT_PLAN.md` §7.1b). Original text:

**Open-loop sanity tests, no tether, basics only:** Modules 1–3 as Warp kernels with parameters from a config,
constant (or simple scheduled) T and u, f_ext = 0, w = 0. E.g. gliding with T = 0, constant-input climb or turn;
check signs, energy, and the analytically checkable pieces (air data, exp map + Taylor branch, renormalisation, free
fall with aerodynamics off). Requires first: C.3 decision, C.4 issue 1 (C_L0) and issue 5 (FRD → FLU); limits
(issue 2) can be placeholders for open-loop tests.
