# Cooperative transport with non-stop fixed-wing carriers — project plan and context

Handoff document for Claude Code. It records what has been decided, what was discussed, and what is parked for later.
Last updated: 2026-11-30.

---

## 0. How to work on this project

- **Read the papers yourself, slowly, together with me.** The PDFs are in the repo (see §1). Do not summarise them in one go. We go section by section, and I want to understand where each equation comes from.
- **Never give a definition or an equation without explaining its origin or derivation.** If it is taken from a paper, say which equation and section. If it is derived, show the steps.
- **Mark anything you derive yourself** (not in the papers) as such, so we can check it together.
- **Current focus: the physics engine/simulator only** (§4, step 1). Algorithms, search methods and learning are decided later (§7). Do not start on them unless asked.

Working style (added 2026-11-30, from the sessions on Windows):
- **One thing at a time.** Short, focused replies on the current item. When a side point feels urgent, add it to the parked list (§7.1) instead of raising it now.
- **No option menus.** Don't throw multiple-choice questions at me; discuss in prose and give a recommendation.
- **Never jump to implementation.** No code unless I ask for it.
- **Module workflow for the simulator.** We walk the inverse-dynamics steps of Franchi & Gabellieri **backwards** (Step 9 → Step 0) and build the forward simulator as **modules**. A module is a complete physical unit, not one per paper step (e.g. Steps 9 + 8 form Module 1): extend the current module when the next step belongs to it. Each module is fully specified before moving on: inputs, states and initial conditions, environment, constants and data to source, equations inside, discretisation, output, assumptions, open items. After each module, do a quick **NVIDIA Warp red-flag check** and record it in the module.
- **`codes/memory/SIM_MODEL_NOTES.md` is the bible**: the reference for implementation and debugging. Every module must be crystal clear and traceable to paper equations.
- Only call something "not new" if it already appeared in the steps covered so far.
- **Editing the notes:** no shell or regex scripts, and no long chains of tiny edits; make a change in one go. Ask before adding to the notes unless I asked for it.
- **Fidelity:** simplifications in the simulator (linear polar, dropped terms, etc.) are provisional. The simulator is the ground truth and RL will exploit any model error, so flag every simplification and note what the higher-fidelity replacement would be.
- For the current simulator work: ignore van Goor's paper, and don't infer anything from the old project folder (`codes/memory/old project/`).

---

## 1. Source documents (read them, don't rely on this summary)

| File | What it is | Why it matters |
| --- | --- | --- |
| `fixed_wings_flight_inverse_dynamics.pdf` | Franchi & Gabellieri, *Geometric Inverse Flight Dynamics on SO(3) and Application to Tethered Fixed-Wing Aircraft*, arXiv:2602.17166 (v2, Apr 2026) | Fixed-wing model on SO(3) (FLU convention) and the closed-form inverse flight map: from a CoM trajectory plus external force to attitude, angular velocity, thrust and angle of attack under coordinated flight (β = 0). Includes the tethered-aircraft-on-a-spherical-parallel example, used as our first validation case. |
| `The_Geometry_of_Coordinated_Trajectories_for_Non-Stop_Flying_Carriers_Holding_a_Cable-Suspended_Load.pdf` | van Goor, Gabellieri & Franchi, IEEE Control Systems Letters vol. 10, 2026 | The problem definition: n ≥ 3 non-stop carriers holding a rigid-body load at a fixed pose via cables. The manifold of admissible configurations Mλ, Theorem 2 (immersions S¹ → Mλ), the linear solution λ(t) = A·µ(t) with Proposition 1, and their simulation setup. Code: https://codeberg.org/CGabelli/Coordinated-Trajectories-Nonstop-Carriers-Cable-Suspended-Load |
| `Meeting_3.pdf` | My meeting slides | The three original research directions and the reasoning behind them. |

Related work mentioned (not in the repo):
- Zeng, Matoses Gimenez, Vinitsky, Alonso-Mora, Sun, *Decentralized aerial manipulation of a cable-suspended load using multi-agent reinforcement learning*, CoRL 2025. Multirotors in Isaac Lab + PhysX; a possible base for the simulator.
- Girardello (Sofia): previous work with an NLP-based trajectory generator plus PID tracking (the "2D-plane internal force" type of solution). Ask me for details or code when needed.

---

## 2. The problem in brief (verify against the van Goor paper)

- n ≥ 3 carriers hold a rigid-body load at a **fixed pose** through cables at fixed attachment points. Each carrier must **never stop**, because fixed-wings need forward speed.
- The cable forces must produce the wrench that holds the load. All admissible force configurations have the form f = G†w_d + Nλ, where N spans the (3n−6)-dimensional internal-force null space (van Goor, Theorem 1).
- Mλ is the set of λ for which every carrier's force block P_i(G†w_d + Nλ) is nonzero. It is path-connected when no n−1 attachment points are collinear (Lemma 1, Corollary 1).
- Any smooth periodic λ(t) in Mλ whose carrier directions q_i never stall solves the problem (Theorem 2).
- The linear solution is λ(t) = A·µ(t) with µ(t) = (cos t, sin t), and it works under the mild conditions of Proposition 1. In the paper, A is the lowest-condition-number matrix out of 1000 random ones, with nothing to do with fixed-wing limits.
- **The gap:** van Goor's carriers are double integrators or PID-controlled point masses. No fixed-wing dynamics or limits (airspeed, bank, thrust, stall angle of attack) are checked. Franchi & Gabellieri provide exactly the missing aircraft-level model and feasibility check.

---

## 3. Research directions (from Meeting 3)

- **Direction 2: Online planning of trajectories including fixed-wing carrier dynamics.** Milestones M1 (physics engine / simulator), M2 (feasibility audit), M3 (feasibility-aware generation).
- **Directions 1–3: Explore the benefits of exploiting the whole solution space.** Directions 1 and 3 were merged because they are very similar. Milestones M1 (online tracking with van Goor), M2.1 (stay inside λ = A·µ(t), µ as a Fourier series), M2.2 (the whole space).
- Long-term, the two meet under **trajectory generation**: a general search (Directions 1–3) that respects realistic constraints (Direction 2).

---

## 4. DECISION (2026-11-24/25): the order of work

1. **Direction 2, M1: physics engine / simulator (estimate 2–4 weeks). ← START HERE**
2. **Direction 2, M2: feasibility audit, at least of the van Goor solution**, started after a *preliminary* simulator version and derived from it.
3. **Directions 1–3, M2.1: µ(t) as a Fourier series, searched with a feasibility filter.**
4. **Directions 1–3, M2.2: the whole space.**

Not in the current sequence:
- Directions 1–3, M1 (online NLP over A) is **skipped for now**. Online behaviour will come from picking from the M2.1 repertoire instead.
- Where Direction 2, M3 fits is still open.
- Auditing Girardello's trajectories is optional.

Rejected along the way, recorded so we don't redo it: a separate "static-feasibility gate" (re-selecting A and the orbit period by hand if the audit fails). It was replaced by the feasibility filter inside M2.1, because the van Goor orbit is just the K = 1 point of that search.

---

## 5. Step 1 in detail: physics engine / simulator

### 5.1 Build order (each stage validated before the next)
1. **Single tethered aircraft.** Implement the SO(3) fixed-wing model from Franchi & Gabellieri. Validate on their example, flight on a spherical parallel: the analytic bank angle and the zero-bank locus must match. Their numerical example and parameter tables (Section V, Appendix III) give concrete values to reproduce.
2. **n aircraft, point-mass load.**
3. **Rigid-body load with separate attachment points.** Set up like the van Goor simulations (their Section IV) so results are comparable.
4. **Non-stationary load.**
5. **Further complexity, as needed:** elastic or massive cables, wind and gusts, actuator limits and dynamics, sensor noise, etc.

### 5.2 Requirement: GPU, batched
Batched GPU simulation (thousands of rollouts in one go) is needed from M2.1 onward, **even before any learning algorithm**: searching Fourier-coefficient space means evaluating thousands of independent candidates per generation. So the toolchain should be GPU-first from the start.

### 5.3 Toolchain options (not yet decided)

| Tool | What it is | Can use for | Drawback |
| --- | --- | --- | --- |
| Simulink | MATLAB block-diagram simulation on the CPU | Quick validation of single trajectories | No GPU parallelism, too slow for learning or search |
| Isaac Lab + PhysX | Isaac Lab is the simulation environment; PhysX is the physics engine/solver under it | Learning methods with thousands of parallel GPU rollouts; Zeng et al. (CoRL 2025) is a ready multirotor cable-load base | Non-stop constraints and fixed-wing aerodynamics must be added on top; not very flexible |
| Newton | Newer GPU physics engine built on Warp, with more advanced and flexible solvers (open source: NVIDIA, Google DeepMind, Disney Research) | Same as PhysX, with more freedom in the solver and possible integration with Warp | Younger and less proven |
| NVIDIA Warp | Python framework that compiles our own equations into GPU kernels | Writing the custom kernels directly, with full control over threads, memory and parallelisation | In effect we write our own engine: more work |

Notes:
- Newton and Warp combine: Newton can handle collisions while custom Warp kernels run the aircraft dynamics.
- Our dynamics are mostly forces we write ourselves (aerodynamics plus cable tension), so **pure Warp may be enough**. Add Newton only if we need what it offers beyond that, such as contacts or its ready-made solvers.

### 5.4 DECISION (2026-11-30): NVIDIA Warp, with Newton as the extension path
Written as a justification for the supervisor. Genesis was also considered (it was not in the table above).

**1. What the simulator has to do**
- **Batched on the GPU:** thousands of parallel rollouts, needed from the Fourier/QD search (M2.1) onward, and later for RL.
- **Physics we write ourselves:** the SO(3) fixed-wing model (Franchi & Gabellieri) and the cable tension. There is little or no contact.
- **Ground truth for learning:** RL exploits any model error, so every equation and the integration scheme must be under our control and verifiable.
- **Compatible with the planned algorithm stack:** JAX/QDax for quality-diversity search, PyTorch for RL.

**2. Why Warp**
- Warp compiles our own equations into GPU kernels. Each part of the model specification (`SIM_MODEL_NOTES.md`) maps one-to-one onto a kernel, so the simulator is traceable equation by equation.
- We choose the integration scheme ourselves (e.g. a geometric update on SO(3)) instead of inheriting an engine's.
- It exchanges data with JAX and with PyTorch without copying.
- It is maintained by NVIDIA and stable.

**3. Why Newton as the extension, not a separate engine**
- Newton is built on Warp, so our kernels carry over unchanged.
- It already provides deformable cables (VBD solver) coupled to rigid bodies, if we ever need engine-grade cables.
- Isaac Lab 3.0 uses Newton for its cable objects, so moving to Isaac Lab later stays possible.

**4. Isaac Lab: kept open as the training framework, not chosen as the physics engine**
- Isaac Lab is mainly a framework for running many RL environments in parallel. Zeng et al. (CoRL 2025) built multirotor cable-load transport in it, so it's a relevant base.
- **As a physics engine (PhysX), it has the same problem as Genesis:** PhysX is built for contacts and articulated robots. The fixed-wing aerodynamics and non-stop constraints would be added on top as external forces, with an integrator we don't control. It's also a very heavy install.
- **As a training framework, it stays an option:** it works with Warp kernels and PyTorch tensors, and it can use Newton as its physics backend. Our Warp/Newton simulator could later be wrapped as Isaac Lab environments without rewriting the physics.
- **The decision is deferred to the RL phase.** It doesn't affect the simulator work now.

**5. Why not Genesis**
- Its main strengths are multiphysics (fluids, granular, soft bodies, cloth), built-in rendering, easy scene setup and non-NVIDIA hardware. None of these are needed here.
- Our aerodynamics would sit outside the engine and be pushed in as external forces each step. The integration would be Genesis's own, which we can't control or verify.
- It has no JAX bridge.
- For cables, its claimed advantage over Newton could not be confirmed: no rope or cable example was found, while Newton has documented cable support.

**6. Cable modelling plan**
1. **Massless, tension-only spring-damper** (as in van Goor et al.): written ourselves in Warp, covers build stages 1–4.
2. **Lumped-mass chain:** written ourselves in Warp, if cable sag or dynamics matter.
3. **Engine-grade rope:** not needed for now. If it ever is, Newton's VBD cables.

**7. Costs and risks**
- **More of our own code:** integration, cables at levels 1–2, logging and visualisation. This is the price of control and verifiability.
- **NVIDIA-only:** acceptable, because the available hardware and clusters are NVIDIA, and Isaac Lab is NVIDIA-only anyway. Warp also runs on the CPU for debugging.
- **Newton is young**, with a changing API and experimental Isaac Sim integration. It's only needed at cable level 3, which is not planned for now.

**8. Summary: which tool for which need**

| If you want… | Tool | Nuance |
| --- | --- | --- |
| Multiple types of deformable materials | Genesis | Newton also has deformables (cloth, soft bodies, cables), so this isn't Genesis-only. Genesis is broader: it adds fluids, granular materials and smoke. |
| Cross-vendor GPU support | Genesis | The clearest difference. Warp, Newton and Isaac are NVIDIA-only. |
| Integrated rendering and sensors | Genesis | True, but Isaac Sim/Isaac Lab is the strongest here (photorealistic cameras, lidar, a mature sensor suite). Genesis is the lighter alternative. |
| Broad multiphysics research | Genesis | Its core idea. |
| Custom physics equations | Warp | Our case. |
| Custom GPU numerical algorithms | Warp | Plus zero-copy exchange with JAX and PyTorch. |
| Ready-made rigid-body and cable simulation | Newton | Rigid bodies, articulations and contacts (through MuJoCo Warp), and cables and deformables (through VBD), all built on Warp. |
| Ready-made RL training infrastructure and a robotics ecosystem | Isaac Lab | |

Our position in one sentence: our physics is custom equations, so Warp is the base; Newton adds ready-made cables and rigid bodies if we need them; Isaac Lab remains an option as the RL training framework.

Sources checked (2026-11-30): [Newton README](https://raw.githubusercontent.com/newton-physics/newton/HEAD/README.md), [Announcing Newton](https://developer.nvidia.com/blog/announcing-newton-an-open-source-physics-engine-for-robotics-simulation/), [Newton coupled manipulation tutorial](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/newton-fundamentals/coupled-manipulation.html), [Isaac Lab Newton cable object](https://isaac-sim.github.io/IsaacLab/release/3.0.0/_modules/isaaclab_newton/assets/cable_object/cable_object.html), [Genesis README](https://raw.githubusercontent.com/Genesis-Embodied-AI/genesis-world/v0.4.7/README.md).

### 5.5 Points to keep in mind from the papers
- Franchi & Gabellieri use the **FLU** convention (robotics); aeronautics databases use **FRD**. The pitch and yaw moment signs flip (see their footnote below eq. 26).
- Their inverse map is **pointwise quasi-steady**, not a trim in general. It is a trim only when the trajectory and rotational dynamics are steady.
- They regularise near zero airspeed (∥v_a∥_ε). Their degenerate cases (zero airspeed, zero perpendicular force) are in Section III-B.
- van Goor models cables as spring-dampers in simulation while the planner ignores elongation. Cables can go slack under imperfect tracking (minimum tension occasionally reached zero in their practical simulation).

---

## 6. Steps 2–4 in detail

### 6.1 Step 2: feasibility audit (Direction 2, M2)
- Take van Goor's linear-solution trajectories (optionally Girardello's too). Run them through the Franchi & Gabellieri inverse map, and check the required airspeed, bank, thrust and angle of attack against the aircraft limits.
- Record which trajectories fail, where along the orbit, and **which limit is hit first**. That tells us how to restrict the M2.1 search ranges.
- **Why it comes before M2.1:** Directions 1–3 build directly on λ = A·µ(t). If even the static-load van Goor orbit is infeasible, everything built on it inherits the problem; we would hit the "infeasibility wall".
- The full simulator is not needed, because the inverse map is closed-form, but the audit is derived from a preliminary simulator version rather than written separately.
- This audit **is** the "cheap tier" evaluator for later (§7). If written vectorised over candidates × time samples, we get that almost for free.

### 6.2 Step 3: M2.1, µ(t) as a Fourier series with a feasibility filter
- Keep λ(t) = A·µ(t), but let µ(t) ∈ ℝ² be a truncated Fourier series: µ(t) = µ₀ + Σ_{k=1..K} (a_k cos kt + b_k sin kt), with µ₀, a_k, b_k ∈ ℝ². van Goor's solution is K = 1, µ₀ = 0, a₁ = (1, 0), b₁ = (0, 1).
- **Claim derived in our discussion (not in the paper), to verify together:** the proof of Proposition 1 carries over to any µ:
  - *In Mλ:* f_i = P_i(G†w_d + NAµ) is nonzero for every µ, because P_iG†w_d is outside Im(P_iNA).
  - *Non-stop:* dq_i/dt = 0 only if P_iNAµ̇ = α f_i for some α. If α ≠ 0, this puts P_iG†w_d in the image, a contradiction. If α = 0, rank 2 forces µ̇ = 0.
  - *So:* every carrier keeps moving as long as µ̇(t) ≠ 0 for all t, i.e. µ is any closed planar curve that never stops. The minimum speed ε is still a quantitative bound that must be checked along the orbit.
- Consequence: inside A·µ, staying in Mλ and never stopping hold by design. **The search only has to add fixed-wing feasibility as a filter**: every candidate goes through the inverse flight map, and any candidate that breaks a limit is eliminated.
- Search: quality-diversity (MAP-Elites), mutating the Fourier coefficients (and A, if useful). Candidate behaviour descriptors: clearance distance, solution complexity (e.g. the number of active harmonics), energy consumed.
- Build a repertoire offline and pick from it online (Repertoire-based Online Adaptation). Examples: an eco mode when battery is low, an obstacle-avoidance mode in difficult terrain.

### 6.3 Step 4: M2.2, the whole space
- λ(t) = λ₀ + Σ_{k=1..K} (A_k cos kt + B_k sin kt), with λ₀, A_k, B_k ∈ ℝ^{3n−6}. M2.1 is the special case where all coefficients lie in the image of one fixed A.
- No guarantees by design: every candidate must be checked for f_i(t) ≠ 0 (in Mλ), dq_i/dt ≠ 0 (non-stop, speed > ε) **and** fixed-wing feasibility.
- Methods: QD (MAP-Elites) to scan and build a repertoire; DIAYN (skill discovery via RL, with RL's risks of reward hacking and hard-to-enforce constraints); sampling-based graph search (sample constraint-satisfying nodes in Mλ, connect neighbours with smooth curves, find cycles; MAP-Elites can mutate nodes and classify cycles).

---

## 7. Parked for later (noted, not decided)

### 7.1 Simulator: parked points (come back one at a time)
Raised while specifying Modules 1–3 of `SIM_MODEL_NOTES.md`. Items already recorded inside the notes are only pointed to here.
- **Already in the notes:** damping double-count (resolved: D_ω ω dropped, damping kept in C_passive; to confirm with the professor, §1.3); D_ω sign typo in the paper (§1.3); the global integrator upgrade and the Δt study. **Resolved 2026-12-02:** control-surface effects on forces and the fuller Beard & McLain force model (full B&M implemented, `SIM_MODEL_NOTES.md` §3.6); FRD→FLU conversion (FRD sandwich, §1.3b; I_xz sign to confirm, §2.2); sourcing (repo Aerosonde set used as placeholder, Part C.4b; δ_max and T_max still unsourced).
- **Integrator upgrade: DECIDED 2026-12-03, RK4 is the standard (professor, §8.0).** Next: choose the SO(3)
  variant (RKMK with our exp map vs. quaternion RK4) and how it interacts with Newton's cable/collision stepping.
  Earlier text: **Integrator upgrade: priority raised (2026-12-02), waiting for the professor's input.** Measured in Module 2
  (`SIM_MODEL_NOTES.md` §2.5): explicit Euler at Δt = 0.01 s gives up to 89° attitude error in 10 s for fast
  tumbling. Parked until after the discussion: the energy/momentum checks in `main.py` ("chunk 36"), a high-accuracy
  float64 reference (RK4, Δt/100) as the "A" for tumbling, a Δt = 0.001 comparison run, and the choice of remedy.
  The code structure already supports a swap (modules return derivatives; only the kernel knows the scheme).
- **float32 round-off accumulates linearly in long integrations** (for the integrator upgrade / Δt study). Found in Module 3 stage 2 validation (2026-12-01): adding the same increment dt·v to the position every step rounds the same way each time, so the error grows with the number of steps rather than averaging out (hover case: exactly zero acceleration in float32, yet 12 mm off after 1000 steps; an aircraft 4.5·10⁶ m away: 16.7 m, i.e. relative 4·10⁻⁶ ≈ 30× float32 precision). Consequence: a smaller Δt cuts Euler's error but can increase the round-off, so at some Δt the two meet. Small for now; revisit with the Δt study. Remedies if needed: positions relative to a nearby origin, float64 for position only, compensated (Kahan) summation.
- **Aircraft–load coupling: professor's direction 2026-12-03 (§8.0):** carriers and payload at the same time
  level, then the Newton cable model gives the new tension; the professor's material **arrived as a Simulink model of a similar system; reviewed by the user, our coupling is based on it (user, 2026-12-14; see `CABLE_SIMULATION_NOTES.md` §1 and §12d)**.
  Earlier analysis kept below.
- **Aircraft–load coupling scheme (for the cable module; to discuss with the professor).** Two first-order options
  (x = position and velocity; f_j = cable force on aircraft j):
  - *Simultaneous (plain explicit Euler):* f_j = cable(x_j^k, x_L^k); aircraft and load both updated from step-k
    forces. Matches the integrator validated in Module 3; aircraft and load feel each cable force at the same step.
  - *Sequential / staggered (the user's chain):* aircraft updated with f_j from the previous step → cable force from
    (x_j^{k+1}, x_L^k) → load updated → f_j stored for the next step. Mixed-time forces; the load feels each force
    one step before the aircraft.
  - Same memory and cost (the load state is stored in both). **Stability concern:** explicit Euler adds energy to an
    undamped spring every step, so a stiff spring-damper cable may oscillate with growing amplitude unless Δt is
    small or the damping is enough; staggered and semi-implicit schemes often behave better on springs. Decide with
    the cable stiffness and damping in hand. (Raised 2026-12-01; `SIM_MODEL_NOTES.md` §0.3 currently describes the
    simultaneous version.)
- **Who supplies T(t) and u(t) in the forward simulator.** Open-loop inputs will drift or go unstable; what does a Stage-1 validation run mean without a controller? Possibly trim inputs and initial conditions from the inverse map.
  **Decided 2026-12-03 (user): an inverse controller outside the simulator.** Given a desired trajectory, compute
  the control actions (T, u) — even open loop — and feed them to the forward simulator. Natural candidate: the
  paper's own inverse flight dynamics (Franchi & Gabellieri Steps 1–9: trajectory → T, α, attitude, ω, u). It
  stays outside the simulator (the simulator only takes T, u). Design not started.
- **The tether in the forward direction.** The paper gives the tension magnitude and puts the path on a sphere. Forward, a constant force toward the anchor does not hold the cable length; with a real cable model, tension becomes an output. This is where f_ext (and τ_ext for off-CoM attachment) will come from.
- **Airframe choice:** conventional tail vs. X8 flying wing. It changes the shape of u and of B_eff, and must be consistent across all modules and data sources.
- **The paper gives no numbers** for I_B, D_ω, C_passive or B_eff (all its numerics are translational). Its Codeberg repo has not been checked yet.
- **τ_prop and τ_ext models** (both set to 0 for now, Module 2; slots kept in `rotational_dynamics`). τ_prop is the
  propeller's reaction torque on the airframe (paper eq. 13, τ_prop(u)), mainly about the roll axis. Sources: the
  B&M book models it as T_p = −k_Tp (k_Ω δ_t)², but its Aerosonde table has k_Tp = 0 (no prop torque); the mavsim
  repository computes the propeller torque Q_p from its C_Q fits (motor + propeller model). Since our T is a direct
  input, a τ_prop model would have to be tied to T through such a propeller model.
- ~~**ε floor in the rate terms of C_passive**~~ **Resolved 2026-12-02:** the rate terms' b/(2V) and c̄/(2V) use the
  floored airspeed max(V_a, ε), the same one as in q̄, so they can't divide by zero. (The value of ε itself is a
  separate parked item below.)
- **Scaling and a GPU memory budget in the code.** The simulator must run unchanged from the local GTX 1650 (4 GiB) to cluster GPUs (multi-GPU/multi-node still to discuss). The memory budget must be **computed in the code**, not estimated by hand: bytes per environment for state arrays plus recording buffers (history of selected envs, decimated steps, on-GPU summaries), checked against `wp.get_device(device).total_memory` / `.free_memory` before allocating. N and the recording settings are then chosen from it. Habits from line one: device and N as parameters, state stays on the GPU, no per-step GPU→CPU copies (they force a sync), record on the GPU and copy once. (Raised 2026-11-30.)
- **Launch overhead vs. GPU work.** Measured 2026-11-30 on the laptop (GTX 1650, Warp 1.19, CPU governor in performance mode), with a trivial explicit-Euler step kernel over N vec3 states, 1000 launches:
  - Queuing one `wp.launch` from Python: **~23 µs**, independent of N (it was ~100–130 µs in power-saving mode).
  - GPU time per step: under 23 µs up to N ≈ 5·10⁴, ~29 µs at 10⁵, ~280 µs at 10⁶, ~2.8 ms at 10⁷. It is **memory-bandwidth-bound**: ~48 B read+written per thread per step, ~170 GB/s achieved (the 1650's peak is 192 GB/s).
  - So below N ≈ 10⁵ (for this trivial kernel) the run is **launch-bound**: the GPU waits for Python. Real kernels (Modules 1–3) do more work per thread, so the crossover moves to smaller N. Our batch sizes may sit near it.
  - **These numbers are hardware-specific.** The cluster's CPU (launch overhead) and GPU (bandwidth, number of SMs) will move the crossover. Re-measure there and tune for the big hardware (batch size per GPU, the options below).
  - Options, decided once the real kernels exist: (1) **CUDA graph capture**, which removes most per-launch overhead (per-step values like k must then live in a GPU array); (2) **one fused kernel per step** for Modules 1–3, which also keeps intermediates in registers instead of global memory; (3) **several substeps per launch** (a loop inside the kernel). Architecture for (2)–(3): each module's physics is a `@wp.func` (an inlined device function, traceable to the notes), and kernels are thin wrappers that call them, so fusing or substepping never duplicates physics code.
- **Airspeed floor ε: find a realistic value.** The paper only says "small ε > 0" (after eq. 6). Placeholder in `codes/main.py`: ε = 1.0 m/s. It must be far below any real flight speed (stall speed of the chosen airframe), so it never touches normal flight, yet large enough to keep 1/V_a bounded. The kernel sets a per-aircraft `low_airspeed` flag when V_a < ε, reported as a warning after the run. (Raised 2026-12-01.)
- **Rule (decided 2026-12-03): every aircraft parameter lives in the airframe dictionary** (`params.py`), so
  changing airframe (Aerosonde repo/book, the paper's Sec. V aircraft, X8, …) is one dict swap. To do: move m and
  I_B (J_x, J_y, J_z, J_xz; I_B⁻¹ computed from it) out of `main.py`, and the aircraft limits too (δ_max, T_min,
  T_max). Environment constants (g, ρ, wind) and numerics (Δt, ε) stay outside the dict.
  ⚠ The limits are **dummy placeholders, not real numbers** (`SIM_MODEL_NOTES.md` C.4c; agenda item 8).
- **Parameter set adoption** (`SIM_MODEL_NOTES.md` Part C, C.3 and the C.4 issues). The repo Aerosonde set is the working candidate, **in use in the code since 2026-12-02** (moments, forces, I_B, m = 11 kg, ρ). The model is developed first, and the parameters are decided later. (Parked 2026-11-30.)

- **Optimisation candidates (noted 2026-12-07; negligible now, revisit when profiling):**
  - `air_data` is called twice at state k: once inside `derivatives` (stage 1) and once more in `carrier_step` to log
    α, β, V_a for plotting. Alternative: let `derivatives` also return α, β (one call). Kept separate for now so
    `derivatives` stays the pure right-hand side. Possibly free already: `@wp.func` is inlined and the compiler may
    remove the repeated work (`WARP_NOTES.md` §5), not checked.

### 7.1b Validation and testing (parked 2026-12-02; a proper test campaign is still to do)

Done so far (in `codes/main.py`, switch `TEST = "A" | "B"`): Module 3 A/B/C (exact / float64 Euler / Warp), the
(N_env, n_air) layout test, Module 2 test A (static R) and test B (exact principal-axis spins, RᵀR), ρ = 0
regressions showing the Module 1 and the B&M force wiring change nothing without air, and the coefficient-flip →
FRD-sandwich switch giving bit-identical torques. Unit check of `lift_coeff` against the original eq. 4.10 (no NaN).
**With air on, nothing is validated yet.** **ρ = 0 is the knob to switch aerodynamics off**
(q̄ = 0, so no aerodynamic torque, and later no aerodynamic force).

Parked:
- **Test F, elevator and rudder: PASSES qualitatively (run 2026-12-08, `TEST = "F"`, T_end = 60 s).** Same trim
  start as E (one shared branch `TEST in ("E", "F")`). Elevator step at t = 1 s, held: δ_e = −0.05 (TE up) → nose up,
  slower (≈ 29 m/s), slow climb; δ_e = +0.05 (TE down) → nose down, faster (≈ 44 m/s), descent; new trim close to a
  rough trim estimate (C_m = 0), no lateral motion. Rudder pulse t = 1–2 s, δ_r = ±0.05: nose yaws left for δ_r > 0,
  sideslip builds, the aircraft rolls left (C_ℓβ) and turns left; heavily damped Dutch roll (one small β overshoot);
  then the same slow spiral as E; δ_r < 0 is an exact mirror. With A–F all three control surfaces and thrust have
  been exercised: a quick sanity check of the simulator, not validation and not a full test campaign.
- **Test E, banking: PASSES qualitatively (run 2026-12-08, `TEST = "E"`, T_end = 30 s).** Near-level trim as test D
  (V = 34.4 m/s, T = 18.4 N, nose at α_trim), aileron pulse t = 1–2 s, δ_a = 0, +0.05, −0.05, +0.10 rad. Aircraft 0
  stays exactly straight; aircraft 1 and 2 are exact mirrors (z, V_a identical; roll, β, y opposite); δ_a > 0 gives
  right wing down and a right turn, roll rate proportional to δ_a; after the pulse the bank keeps growing, the nose
  drops, speed builds and the aircraft descends (spiral). First test that exercises the lateral model. Not validation.
  Needed time-varying inputs: host-side schedules `T_sched` (n_steps, N), `u_sched` (n_steps, N, 3), uploaded in the
  launch loop only when they change (`u.assign`, `T.assign`); the plots read the schedules.
  **Next:** Newton for visualisation and collisions (§8.0 item 2a/2b). Remaining qualitative tests (e.g. stall) go
  into the test rig below.
- **Test D, thrust levels: PASSES qualitatively (run 2026-12-07, `TEST = "D"`).** Level start at the glide speed,
  T = 0, D/2, D, 2D (D ≈ 18.4 N, trim estimate). With the elevator fixed, thrust changes γ, not the speed: all four
  keep V_a ≈ 34–35 m/s, γ goes from ≈ −10° to ≈ +10°, T = D holds altitude (≈ 5 m lost in 60 s); total energy falls
  for T < D, is ≈ flat for T = D, rises for T = 2D. The small phugoid at T = D comes from the non-trim start (α = 0
  vs. trim 0.28°). Thrust through the CoM and independent of airspeed (SIM_MODEL_NOTES §2.3). Not validation.
- **Test C, a gliding aircraft: PASSES qualitatively (run 2026-12-07, `TEST = "C"` in `main.py`, RK4).** Four
  aircraft from 20–40 m/s all settle into the same steady glide (decaying phugoid), close to a rough trim estimate
  (C_m = 0, force balance: α ≈ 0.3°, γ ≈ −10°, V_a ≈ 34 m/s); total energy only decreases; lateral states stay
  exactly 0. Qualitative only, not validation (no benchmark). It does not exercise the lateral dynamics at all.
  Original plan (agreed 2026-12-02): One aircraft, full aerodynamics, T = 0,
  δ = 0, starting wings level near cruise speed. A correct model settles into a steady glide: nose slightly down,
  roughly constant airspeed, gently sinking (glide ratio of the order of L/D). Sign errors show up as obvious
  nonsense (climbing without thrust, flipping over, divergence). Cheap sanity check of Modules 1–3 together before
  the detailed C1/C2 tests. (Explicit Euler's accuracy limits apply, §8.1.)
- **Move the validation out of `main.py` into `codes/tests/`**, one file per module/block, runnable after every change.
  **Test rig and automation (agreed 2026-12-08, later):** the quick sanity tests A–F live as `TEST` switches in
  `main.py` and are checked by eye plus ad-hoc numbers. A proper rig should turn them (and many more cases: stall,
  larger inputs, combined inputs, wind, long runs, several environments) into automated tests with pass/fail
  criteria, runnable after every change.
- **Module 2:** energy/angular-momentum checks ("chunk 36"); a high-accuracy float64 reference (RK4, Δt/100) as
  the "A" for tumbling (dry-run results in `SIM_MODEL_NOTES.md` §2.5); a perturbed intermediate-axis spin
  (tennis-racket flip) against the known flip period; Δt studies. Depends on the integrator discussion (§8.1).
- **Module 1, C1 (numbers):** a test kernel calls `aero_torque` with chosen inputs; compare with an independent numpy
  path: convert the inputs to FRD, apply B&M's equations with the printed numbers, convert the moments back to FLU.
  Checks the conversion function and the equations together.
- **Module 1, C2 (signs/physics):** roll damping (an initial p decays), pitch stiffness (nose above the flow pitches
  back and oscillates with damping), weathervane (sideslip → nose turns into the wind), elevator (+δ_e, trailing edge
  down → nose down), and similar for aileron and rudder.
- **Further tests (C3, C4, …)** as modules are added: stage 3 aerodynamic force, trim and steady flight, the
  spherical-parallel validation case from the paper (`PROJECT_PLAN.md` §5.1).
- **Benchmarks with real data (professor, 2026-12-03):** find published experiments for a specific airframe
  (flight tests, wind tunnel, identified models), plug its parameters into our simulator and compare. Candidate to
  check (not verified): the Skywalker X8 models identified from wind-tunnel/flight data by an NTNU group (~2018),
  which is also the flying-wing option of the airframe choice. Search not started.
- **Comparison with the book's own simulator:** the companion mavsim code (Python; Matlab/Simulink versions may
  exist, to check) at https://github.com/randybeard/mavsim_public. Same inputs and initial conditions, compare
  trajectories (mind FRD/NED vs. our FLU/z-up).

**Plotting for the qualitative tests (agreed 2026-12-07).** All against time. Recorded in the kernel during the run
and plotted once at the end.
- **Now:** acceleration v̇ and position/velocity (x, y, z); inputs (T, δ_a, δ_e, δ_r); angular acceleration ω̇ and
  ω; orientation as ZYX Euler angles of R **in FLU** (roll about x, pitch about y with + = nose down, yaw about z
  with + = nose left); α and β; airspeed V_a and ground speed ‖v‖ (equal while w = 0); flight path angle
  γ = asin(v_z/‖v‖) and course χ = atan2(v_y, v_x) (where the aircraft moves, vs. where the nose points); energy
  (kinetic, potential, total); 3D trajectory (not vs. time).
- Kernel-side vs. host-side: quantities that need the aero model (α, β, V_a, v̇, ω̇) are logged **in the kernel**
  from stage 1 of the RK4 step (= the values at state x_k, from the same code that drives the dynamics; no duplicate
  aero model in numpy). Pure kinematics (speeds, γ, χ, Euler angles, energy) are computed on the host from the
  logged p, v, R.
- **To plot later (parked):** aerodynamic forces L, D, Y (wind frame) and L/D; aerodynamic moments τ_aero (needed in
  the next tests, e.g. C2); load factor n = L/(m g) (= 1 in level flight, 1/cos φ in a level turn: a check for the
  banking test); saturation flags (u, T clamped) and the low-airspeed flag.
- **Combined plots, all aircraft of one environment (to plot later; they coordinate and carry a load together):**
  one 3D figure with all trajectories (later with the load and the cables); inter-aircraft distances and relative
  positions over time (formation geometry); later cable lengths/tensions, the load's position/attitude, and each
  aircraft's offset from its reference trajectory.
- **To do:** a display-convention parameter (FLU or FRD) for the plotted angles. For now FLU, as in the whole code.

### 7.2 Algorithms and search

- **Two-tier evaluation for the search.** A cheap tier for every candidate (closed-form λ(t), q_i(t), inverse flight map; one array operation over candidates × time) and an expensive tier for survivors and elites only (full batched rollouts). Decision: build the full simulator first, learn its quirks, then derive the cheap tier from it.
- **Algorithm stack: JAX on top, Warp underneath.**
  - Warp ↔ JAX: zero-copy array exchange (`wp.from_jax` / `wp.to_jax`, via DLPack). `warp.jax_experimental.jax_kernel` / `jax_callable` let Warp kernels be called inside jitted JAX code, with optional autodiff (`enable_backward`).
  - Caveats: the JAX bridge is experimental, and scalars passed to Warp kernels must be static in JAX, so pass per-candidate parameters as arrays.
  - Newton ↔ JAX: Newton's native tensor API is PyTorch/NumPy, but its data are Warp arrays, so `wp.to_jax` works. MuJoCo Warp (a Newton solver) is also reachable from JAX through MJX.
- **QDax:** a JAX-based quality-diversity library that runs the whole MAP-Elites loop on the GPU. A candidate for M2.1/M2.2.
- **Direction 2, M3: feasibility-aware generation.** Fixed-wing limits as constraints in Girardello's NLP; MPC, possibly distilled into a policy (MPC online is probably too expensive); an RL policy that evolves as the physics engine gets more complex, or model-based RL; warm-starting from the model-based solution to avoid reward hacking (as done in my thesis).
- **Directions 1–3, M1: online tracking.** Optimise A in an NLP online (carrier speed > ε, obstacle clearance, Proposition 1 conditions); PID tracking as in Girardello; changing A mid-orbit needs a smooth transition (e.g. blending) to keep λ(t) continuous.
- **Combining the two directions:** a general search with realistic constraints, e.g. QD over Fourier coefficients with each candidate screened by the inverse flight map. Feasibility enters as a hard filter or as an extra behaviour descriptor (e.g. margin to the stall angle of attack).
- **Scenarios for later:** an obstacle on one carrier's orbit; load imbalance; one carrier low on battery; energy-efficient vs. fast solutions.

---

### 7.3 Index of everything parked or tabled by the user (checked against the conversation 2026-12-13)

One line each; the details are where the pointer says. Not decisions, only "come back to this".

| parked item | when | details |
|---|---|---|
| **Cables and load** | | |
| Young's modulus of the cable (3 GPa now) | 12-12 | §8.0 item 2g |
| dissect the whole cable + coupling part together | 12-12 | `CABLE_SIMULATION_NOTES.md` §13 |
| cable attached away from the carrier's CoM | 12-12 | §8.0 item 2f |
| bobbing of the carriers (user: will think about it) | 12-13 | CABLE §12e point 2, §12f B1 |
| Dyneema cable: two cables, elastic catenary, λ + D, ... | 12-11 | CABLE §6, §12a |
| slack → taut snap test; cable collisions; slack and break flags | 12-11 | CABLE §12c item 3, §12f |
| ground contact of the load (take-off, landing) | 12-12 | §8.0 item 2e |
| cable force noise at small dt (float32 world positions); candidates: float64 positions, or another solution. Avoided for now by flying tests G/H at 100 m | 12-14 | CABLE §12f B5 |
| sourced nylon damping and diameter | 12-12 | CABLE §12d point 7, §13.15 |
| **Collisions** | | |
| aircraft–aircraft test and tunnelling, before close formation | 12-10 | §8.0 item 2b |
| collision boxes derived from the airframe numbers | 12-08 | `SIM_MODEL_NOTES.md` §0.4 point 3 |
| **Controller / planning** | | |
| inverse map with the surfaces' effect on lift, drag and side force (paper's iteration after eq. 28; side force conflicts with β = 0); and relaxing β = 0 itself (paper Sec. III-B, "can of worms", user) | 12-15 | §8.0 item 5b |
| pipeline trajectory → map → simulator → feasible?/plots; trajectory generator from x(t), y(t) samples; reports folder | 12-15 | §8.0 item 5b |
| trajectory module: desired load state → wrench → cable forces → carrier paths (separate module, before the inverse map) | 12-14 | §8.0 item 5b |
| **For the professor (pending discussion)** | | |
| role of the inverse controller | 12-10 | §8.0 item 5, §8.1 |
| cable length and system sizing | 12-10 | §8.1, `SIM_MODEL_NOTES.md` §0.5 |
| **Performance** | | |
| CUDA graph of the whole step, `replicate`, GPU memory, double `air_data` call | 12-10 | `WARP_NOTES.md` §8, §7.1 |
| **Validation and parameters** | | |
| test campaign / automated test rig, mavsim comparison | 12-02 | §7.1b, §8.0 item 4 |
| dummy limits (T_max, deflections), parameter set, stall speed / C_L,max | 12-01 … 12-10 | `SIM_MODEL_NOTES.md` C.4c, §8.0 item 3 |
| energy/momentum checks in the code ("chunk 36") | 12-02 | §7.1 |
| float32 drift of positions | 12-01 | §7.1, CABLE §13.14 |
| propeller torque τ_prop = 0 | 12-01 | `SIM_MODEL_NOTES.md` §2.3 |
| **Plots and replay** | | |
| plots of aero forces and moments, saturation flags | 12-07 | §7.1b |
| FLU / FRD option for plotted angles | 12-07 | §7.1b |
| telling overlapping environments apart; a proper 3D aircraft model | 12-08 | §9.8 |
| crashed objects turn red in the replay: aircraft, and now also load and cables | 12-08, again 12-14 | `SIM_MODEL_NOTES.md` §0.4 point 1 |


## 8. Open questions

### 8.0 Professor meeting 2026-12-03: outcomes (as reported by the user)
Meeting material: `documentation/meeting_2026-12-03/` (`meeting.tex`/`.pdf`, `meeting.pptx`).
1. **FRD → FLU: approved**, but frame it as a **rigid-body transformation between the two frames**: T =
   diag(1, −1, −1) = R_x(π), a proper rotation (det +1), so vectors and pseudo-vectors (ω, τ) both transform as
   v_FRD = T v_FLU and the inertia as I_FRD = T I_FLU Tᵀ (which gives the I_xz sign flip directly). Same code, new
   explanation (`SIM_MODEL_NOTES.md` §1.3b).
2. **Discretisation: RK4 is our standard.** Open: the RK4 variant on SO(3) (Lie-group RK4/RKMK reusing the exp map,
   or quaternion RK4 + normalisation); to decide before coding (§7.1).
3. **Newton: use it for rendering, collisions and the tether**, i.e. fully exploit it and merge it with our kernels,
   as long as it doesn't cost too much runtime (measure). Supersedes the "Warp now, Newton only if needed" stance of
   §5.4.
4. **Validation: find known benchmarks**, e.g. published flight-test or wind-tunnel data for a specific airframe;
   plug its numbers into our simulator and compare (§7.1b). Our planned tests are fine in addition.
5. **Coupling: no mixed time levels** between carriers and payload. Update carriers and payload (same step), these
   states are the input to the Newton cable model, which returns the new tension. The professor will send a
   detailed document on coupling: **arrived as a Simulink model of a similar system; reviewed by the user, our coupling is based on it (user, 2026-12-14; see `CABLE_SIMULATION_NOTES.md` §1 and §12d)**.
Not reported back (assumed fine or not discussed): D_ω drop, force decomposition, airframe choice, τ_prop.

**WORK AGENDA (next days, from 2026-12-03; order may change when the coupling document arrives):**
1. **RK4 on SO(3).** **Implemented 2026-12-07** (RKMK4, `SIM_MODEL_NOTES.md` §2.6); not validated (no benchmark yet). Choose the variant (Lie-group RK4 / RKMK reusing `so3_exp`, or quaternion RK4 +
   normalisation), then implement RK4 for all states (p, v, R, ω) in the kernel. Re-run the tumbling comparison
   (`SIM_MODEL_NOTES.md` §2.5) to confirm the gain.
2. **Newton, four separate pieces:**
   - a. *Rendering / visualisation:* use Newton's viewer to watch the aircraft (and later cables and load).
   - b. *Collisions:* contacts (ground, obstacles, aircraft–aircraft) from Newton.
     **Implemented 2026-12-10** (detection only, no contact physics: `SIM_MODEL_NOTES.md` §0.4); ground crash
     test passes. The old "below z = 0" warning in `main.py` was removed (2026-12-10).
     **⚠ BEFORE TRUSTING ANY CLOSE-FORMATION RUN (decided 2026-12-10, to do as soon as aircraft fly close):**
     (1) **aircraft–aircraft crash detection is NOT properly tested** (first hit seen 2026-12-12 in test G: two
     wing tips, plausible: CoMs 2.94 m apart, span 2.9 m, d_crash 0.1 m); test it first, e.g. two aircraft on
     converging paths. (2) **Tunnelling:** checks are once per step; at ≈ 70 m/s head-on closing speed the aircraft
     move ≈ 0.7 m per step, more than the wing box (0.02 m thick) or the fuselage (0.12 m), so two aircraft can pass
     through each other between two checks and the crash is never seen. Fix to discuss then (swept check, or shapes
     inflated by the distance moved per step). Details: `SIM_MODEL_NOTES.md` §0.4 point 4.
   - c. *Tether:* Newton's cable model (VBD or other) as the cable between carriers and load; it returns the
     tension (ties to item 6).
     **In progress (2026-12-10/11):** sizing in `SIM_MODEL_NOTES.md` §0.5; all experiments, findings (float32 ×
     stiff cable), wrong hypotheses and options in `CABLE_SIMULATION_NOTES.md`. Working setup: nylon-like tether
     (Dyneema tabled), Newton rod with 1 m segments, kinematic end segments, per-cable midpoint origin, λ readout
     (≈ 1 % up to 90 m). **Done 2026-12-13:** load, coupling loop, `main.py`, replay (items 2e, 2f).
   - d. *Integration and runtime:* how our Warp kernels and Newton's solver step together, and measure the runtime
     cost against our fused kernel (professor: fine as long as it doesn't penalise runtime too much).
     Collisions measured 2026-12-10 (`codes/benchmarks/time_collisions.py`): ≈ +1 ms per step, launch-bound,
     roughly independent of N_env; decision: keep Newton's `collide()`. Parked optimisations (CUDA graphs first,
     `replicate`, memory): `WARP_NOTES.md` §8.
   - e. *Load dynamics:* 6-DoF rigid body, equations and load agreed 2026-12-12 (`SIM_MODEL_NOTES.md` §0.7).
     **To do later:** (1) aerodynamic drag on the load (needed once it moves or there is wind); (2) ground contact
     of the load (start on the ground, lift-off, touchdown); until then touching the ground is a crash.
   - f. *Coupling loop:* design in `CABLE_SIMULATION_NOTES.md` §12d (points 1–2 agreed 2026-12-12). **Parked:** cable
     attachment on the carrier away from its CoM (extra torque on the carrier); at the CoM for now.
     **Status 2026-12-13:** wired into `main.py` (test "G"); wide load 5 × 5 m; findings in `CABLE_SIMULATION_NOTES.md` §12e
     (carriers pulled together without control; carriers bob on their cables, an aircraft-model effect; cables clamped to
     pull only). Load and cables are in the replay. **TO DO NEXT, in this order (user, 2026-12-13):
     (1) aerodynamic drag on the load and (2) drag on the cables (TOP PRIORITY)**; (collisions of load and cables: done 2026-12-14); then: ~~load in the collision model~~
     (load–ground, load–aircraft, cables); slack → taut snap test; runtime; control of the carriers.
     Reason seen in test "H" (climb + banked turn, same commands for all carriers, no control): the load swings out to 75°
     and its swing hardly dies out, because nothing but the cables acts on it.
     **First numbers and worries for the drag, and the full list of open problems: `CABLE_SIMULATION_NOTES.md` §12f.** Main
     worry: the 5 × 5 m panel weighs only 10 kg; as a solid body at 40 m/s it would feel ≈ 1000 N or more (its thrust budget is
     ≈ 4 × 23 N). What the load is aerodynamically must be discussed first.
   - g. *Cable, to revisit:* (1) **PARKED: Young's modulus.** We use 3 GPa (bulk nylon); a measured nylon mooring rope is
     0.8–0.9 GPa at low load, ≈ 3.1 GPa at high load (`CABLE_SIMULATION_NOTES.md` §12d point 7). It matters for the
     bobbing of the carriers (§12e: growth 0.15 /s at 3 GPa, 0.05 at 1 GPa). (2) **Dissect the whole
     cable + coupling part with the user**: full explanation in `CABLE_SIMULATION_NOTES.md` §13.
3. **Benchmark search:** published experiments for a specific airframe (flight tests, wind tunnel, identified
   models), plug its numbers into our simulator and compare (§7.1b; candidate to check: Skywalker X8, NTNU).
   **Also collect single benchmark numbers** (published performance figures) and compare each one against our
   simulator; each covers only one aspect, but each is a real check. **First one (2026-12-10): stall speed.**
   - Published (manufacturer or user data; not flight tests): Skywalker X8 stall ≈ 14 m/s (forum reports),
     cruise ≈ 17–20 m/s; Skyeye 5000 / Mugin-5 stall 55 km/h ≈ 15.3 m/s (vendor; VTOL variant 65 km/h), cruise
     120 km/h ≈ 33 m/s; Aerosonde: no stall speed published, Mk 4.4 cruise 62 kt ≈ 32 m/s (15 kg), Mk 4.8
     47–70 kt ≈ 24–36 m/s (54 kg MTOW). The inverse-dynamics paper gives cruise bands only (Class A 15–25 m/s,
     Class B 25–30 m/s), no stall or minimum speed.
   - **⚠ Problem found in our model (my own estimate, V_s = √(2mg/(ρ S C_L,max))):** B&M's stall blending
     (α₀ = 0.47 rad, M = 50) gives C_L,max ≈ 2.42 at α ≈ 24°, so our Aerosonde (11 kg, S = 0.55 m²) stalls at
     ≈ 11.3 m/s; a realistic C_L,max of 1.2–1.4 for this class gives ≈ 15–16 m/s. Our simulator lets the aircraft
     fly too slow and at too high α (an RL agent would exploit it; cf. the stall FLAG in `SIM_MODEL_NOTES.md`
     §3.3). To fix with the benchmark airframe (realistic α₀ / C_L,max) and an α > α_max validity flag.
4. **Our own validation tests**, alongside item 3: glide test; banking, stall, climb/descent tests (qualitative
   behaviour); per-module sign and number checks; comparison with the book's simulator (mavsim) (§7.1b).
   **2026-12-08:** quick qualitative sanity tests C–F done (glide, thrust, aileron, elevator, rudder). Still needed:
   a **proper test rig** with scenarios, pass/fail criteria and automation (§7.1b), and the mavsim comparison.
5. **Inverse controller outside the simulator:** desired trajectory → T, u, even open loop; candidate: the paper's
   inverse flight dynamics, Steps 1–9 (§7.1). Needed to drive items 3–4 with meaningful inputs.
   **Restrictions of the paper's inverse map (noted 2026-12-10):** it covers only a restricted class of flight:
   coordinated flight β = 0 imposed (Step 3), which makes the attitude unique and removes a degree of freedom;
   pointwise quasi-steady inversion (Step 6: α and attitude change instantly, rotational lag ignored); control
   surfaces assumed not to affect lift/drag (Step 5); linear pre-stall polar, thrust along the body axis; the
   trajectory is given and feasibility only checked afterwards (no search); wings-level tie-break when the lateral
   force ≈ 0. So it excludes possible trajectories (sideslip, dynamic manoeuvres, force shaping with the surfaces,
   flight near stall). Our forward simulator has none of these restrictions, so a search in it can go beyond them;
   but the excluded regions are also where our model is least trustworthy (large β, near stall: see the stall-speed
   finding, item 3), where a search would exploit model errors. Needs a balance.
   **OPEN design question (user, 2026-12-10): what is the controller's role in the final system?** Not only test
   inputs. Options:
   - (a) **End-to-end:** the search (RL) outputs T, u directly. Full use of the physics; hardest to learn; exploits
     model errors most.
   - (b) **Paper's inverse map as the layer below the search:** the search acts in trajectory space, the map turns
     a trajectory into T, u. Transparent, but limited to coordinated, quasi-steady, pre-stall flight.
   - (c) **A more transparent but less restricted inverse map** (my recommendation, to discuss): search in
     trajectory space plus the freedoms the paper fixes (e.g. β, dynamic attitude), with the validity region made
     **explicit bounds** (α ≤ α_max, |β| ≤ β_max, thrust, load factor) instead of being enforced implicitly by
     restrictive assumptions. Balance between exploiting the controls and staying where the model holds.
   To raise with the professors (the 2026-12-03 meeting only placed the inverse controller "outside the simulator").
   **PARKED (2026-12-10) until the user has discussed it with the professor.**  a **new inverse
   controller** may need to be designed (not the paper's map as is); to be thought through then.
   **5b. Agreed with the user 2026-12-14 (nothing coded yet). PRIORITY NOW: the paper's inverse map, before drag**, so that the
   discussion with the professors is productive.
   - The map is **not a controller**: no feedback, the actual state never enters (paper, Sec. I: "trajectory inversion ... rather
     than a control-law structure").
   - Structure: trajectory module (4 paths and f_ext(t) for all t) → inverse map for each carrier separately → T(t), u(t) →
     `T_sched`, `u_sched`. τ_ext = 0 (cable at the CoM), no wind.
   - **f_ext is known, not measured:** the plan makes forces and paths together. A later closed loop has one job, keeping everyone
     on the trajectory; the force then follows, more or less. Check by plotting planned against actual f_ext.
   - **Solving for α (step 6), for the meeting / a slide (2026-12-15):** eq. 29 with our FULL lift and drag curves (C_L0, stall), not the
     paper's linear ones (their simplification; the general eq. 23 allows any curves). Solved by **bisection** on [α_lo, α_hi], with
     α_hi below stall: no derivative of the curves needed, always stays in the valid range, and only one root there (residual
     falls with α below stall). **The sign check at the two ends is a feasibility test for free:** same sign at both ends →
     no α can give the required force at that sample → NaN = "not flyable here". (+,+): not enough lift even at the edge of stall
     (too slow, too tight a turn); (−,−): too much lift even at α_lo (needs strongly negative lift). T is kept with its sign
     (eq. 23 hides it under a square root): T < 0 = path asks to brake harder than drag can → also not flyable.
     Code: `codes/control/inverse_map.py` (`trajectory_frame` steps 0–3, `solve_alpha_thrust` step 6, `attitude` step 4).
   - **Derivatives in steps 7–8, FOR THE PROFESSOR (2026-12-15; professor likes clean analytical solutions):** R is built from v
     (→ e_a) and F_req = m a − m g − f_ext (→ n), so ω needs ȧ and ḟ_ext, and ω̇ needs ä and f̈_ext (user's point: only the
     derivatives of the force are needed, then the unit-vector and cross-product rules mechanically). **But α(t) also changes**:
     ċ contains α̇, and α comes from solving eq. 29, so α̇ (and α̈ for ω̇) needs implicit differentiation of eq. 29: the messy
     part. Paper's circle: α constant, α̇ = 0, analytic is easy. Van Goor paths: p(t), f(t) are smooth formulas, so jerk, snap,
     ḟ, f̈ are available exactly. **Our choice: numerical** (differences of R between neighbouring samples): handles α̇ for
     free, works on any sampled path, error tiny for smooth paths and small Δt. The analytic version can replace it later
     (e.g. inside an optimiser) without changing anything else. Ask the professor whether the analytic route is wanted.
     **Is the numerical Ṙ "valid"?** A rotation's derivative must be a pure turn, Ṙ = [ω]× R (each axis: ė ⊥ e). Central differences
     (np.gradient) take the chord, not the tangent, so they add an O(Δt²) error that also contains invalid stretch/shear parts. **Eq. 24
     filters these out:** ω = ½ Σ e × ė = the antisymmetric part of Ṙ Rᵀ; the symmetric (stretch/shear) part cancels. Only the
     small error in the valid part remains. Tested 2026-12-15 on a rotation with known body rates, Δt = 0.002 s: ω error 2e-6 rad/s,
     ω̇ 6e-6 rad/s² (3e-3 at the two end samples, with edge_order=2; 0.5 without). ω̇ is a plain vector: no constraint.
     scipy `RotationSpline` tested too: ω fine (body frame, 7e-5), but its "angular acceleration" matches neither the body nor
     the world derivative (error 0.12): not used. scipy `elementwise.find_root` used for α (identical to our bisection).
   - **FIRST OPEN-LOOP FLIGHT, FOR THE PROFESSOR (test "I" in `main.py`, 2026-12-15).** Level circles, no cable, V = 25 m/s,
     radii 80 / 100 / 150 / 200 m, Aerosonde, dt = 0.002; map → `make_flyable` → T_sched, u_sched; start state from the map.
     Map: 0 infeasible samples. Flight: on the circle for the first seconds (0.06–0.14 m off after 1 s), then the bank fades;
     the wide circles roll through wings level at ≈ 45 s and spiral-dive the other way (200 m: bank 17.7° → −55° at 60 s,
     455 m off, speed 25 → 34 m/s, β up to 1.2°). 80 m barely affected (38.5° → 34°).
     **Deciding test (scratch, same coefficients zeroed in map AND simulator):** zeroing C_Y_δa, C_Y_δr → still spirals;
     zeroing C_L_q, C_L_δe, C_D_δe → much better (200 m: 140 m off at 60 s); **zeroing all five → every circle holds 60 s
     to ≤ 0.3 m, bank constant, still open loop.** So: (1) the map and our whole chain are right (incl. FRD sandwich);
     (2) the drift comes entirely from the paper's simplifications (step 5: surfaces/pitch rate do not change lift; side
     force left out of the β = 0 frame), the q/elevator lift terms the most; (3) wide, gentle circles are most sensitive
     (spiral mode suspected, not checked separately). Fix: the paper's iteration (parked item). Meeting point: "step 5 is not
     harmless: with it an open-loop circle is lost within a minute; without the mismatch the same circle holds exactly."
     **Suggested fix, from the paper (Step 9, "Remark on coupling and feasibility", after eq. 28):** "Steps 5–9 should be
     iterated: initialize with u = 0, solve for α, T, compute a new u, and update the aerodynamic forces in (20) until
     convergence." Covers the elevator terms (C_L_δe, C_D_δe) as written; the pitch-rate lift (C_L_q) fits the same loop
     (q known after step 7; our extension, not in the paper); the side force (C_Y_δa, C_Y_δr) is NOT covered (needs β ≠ 0).
     **User (2026-12-15): this has priority, before attaching any cable.** Not designed or coded yet; my sketch only:
     ΔC_L = C_L_q (c̄/2V) q + C_L_δe δe, ΔC_D = C_D_q (c̄/2V) q + C_D_δe δe added to the curves in step 6 (per-sample arrays
     passed to find_root as args), loop until u stops changing. Expected test: with C_Y_δa, C_Y_δr removed from the simulator
     the circles should then hold; with the full simulator the remaining drift = side force only.
   - **Paper, Sec. V, possible typo (2026-12-14, my arithmetic):** L = 20 m, θ = 60° and r = 18.544 m do not agree (20 sin 60° = 17.32 m);
     18.544 m fits θ ≈ 68°. The zero-bank tension 16 N of Fig. 2 fits r = 18.544 m. Worth a word with the authors / professor.
   - **Decision (user, 2026-12-15): the map ignores C_L_q, C_L_δe, C_D_δe, C_Y_δa, C_Y_δr for now** (as the paper); the
     iteration above is the next step.
   - **TO DO (user, 2026-12-15): a full pipeline from trajectory data to validation.** Not designed yet.
     1. **Pipeline file / clean plugin:** input = trajectory (per carrier) → inverse map → `make_flyable` → simulator run →
        output = feasible or not (map flags + simulator outcome: crashes, how far off the path) + the run's plots / replay.
     2. **Trajectory generator:** plug in arrays x(t), y(t) (z(t)) of samples → the p, v, a (and f_ext) the map needs.
        (My idea, not agreed: a smooth fit, e.g. scipy `CubicSpline` / `make_interp_spline`, and its derivatives.)
     3. **A folder for reports** (map reports, run summaries) instead of files dumped where the script runs
        (2026-12-15: `inverse_map_report_ac*.txt` landed in the repo root).
   - Trajectory module (parked, separate): forces first, desired load state → wrench → f = G†w_d + Nλ → paths.
   - Showcase, open loop: (1) one aircraft on the paper's circle (Sec. IV), which also checks the map; (2) the full system
     flying the van Goor trajectory with a **stationary load**. Failure expected; it is the point: better trajectories or feedback needed.
6. **Coupling.** Rough direction already given (§8.0 item 5): carriers and payload updated at the same time level,
   their new states go into the Newton cable model, which returns the new tension for the next step; no mixed time
   levels. The professor's material **arrived as a Simulink model of a similar system; reviewed by the user, our coupling is based on it (user, 2026-12-14; see `CABLE_SIMULATION_NOTES.md` §1 and §12d)**.
7. **Housekeeping:** **Done 2026-12-07** (`airframe` variable in `main.py`, `inertia_FLU` in `params.py`). Move m, I_B and the limits (δ_max, T_min, T_max) into the airframe dict (§7.1).
8. **Source the dummy placeholders** (`SIM_MODEL_NOTES.md` C.4c): δ_a,max, δ_e,max, δ_r,max (0.5 rad), T_min (0 N),
   T_max (10⁶ N) are invented, not real numbers. Source them with the airframe (ties to item 3: a benchmark airframe
   would come with its own limits).

### 8.2 Meeting preparation (collected 2026-12-14/15; the user picks what to discuss and show; nothing decided)
Draft, to be turned into the LaTeX document + slides (feedback-meeting-docs-latex). Details behind each line: the pointers.
- **To show (progress):** load (6-DoF) + 4 Newton cables + coupling (§8.0 2e–2f); dt = 0.002; collisions of load and cables
  (CABLE §12e-bis); demos (`DEMO_TESTS.md`); inverse map coded + first open-loop flight and the deciding test (§8.0 5b).
- **Decisions needed:** role of the controller / inverse map (feedforward map + who does feedback); what the load is
  (mass, size, speed → drag); airframe with real limits (T_max, δ_max, stall: our C_L,max 2.42 too high); cable (length,
  material, diameter, E); what counts as validation; start the feasibility audit in parallel?
- **Inverse-map points:** not a controller (paper says so); f_ext known from the plan, closed loop only keeps the trajectory;
  full lift/drag curves in eq. 29 + bisection/find_root, sign check = free feasibility test, T < 0 kept; numerical
  derivatives vs analytic (α̇ via implicit differentiation) and why the numerical Ṙ is safe (eq. 24 filters); step 5 not
  harmless (open-loop result) + the paper's iteration; side force / β = 0 can of worms; zero airspeed = failure (surfaces
  can do nothing); paper Sec. V typo.
- **Coupling:** built on the professor's Simulink (massless spring) → Newton cable with mass and sag, velocity correction,
  damping; open: does their spring have the slack cutoff?
- **Findings to ask about:** carriers pulled together by leaning cables; bobbing on taut cables (physical?); cables crossing
  over a still load when carriers fly full circles (geometry; to see in the full-system showcase).
- **Planned tooling (to mention):** pipeline from trajectory data to validation (map → simulator → feasible?), trajectory
  generator from sampled x(t), y(t), reports folder (§8.0 5b).
- **Quick confirmations:** D_ω dropped; force decomposition with β ≠ 0; τ_prop = 0.

### 8.1 To discuss with the professor (collected 2026-12-02; discussed 2026-12-03, outcomes in §8.0)
- **MAJOR: explicit Euler is not accurate enough for fast rotation** (`SIM_MODEL_NOTES.md` §2.5). At Δt = 0.01 s,
  a torque-free tumbling aircraft (‖ω‖ ≈ 3.7 rad/s) has 89° attitude error after 10 s and gains 19 % rotational
  energy out of nothing (3.4° and 1.8 % at ‖ω‖ ≈ 1.4 rad/s). Not a bug: explicit Euler holds the rates constant over
  a step and errors compound when the rates depend on the state. The same will affect translation once aerodynamics
  make a depend on v and R. Options: smaller Δt (first order: ~10× better at Δt = 0.001, 10× cost), Lie-group RK4,
  semi-implicit/symplectic schemes. Likely obligatory before trusting the simulator.
  **Update 2026-12-03:** at realistic rates the drift is still large over long horizons: Δt = 0.01, 60 s →
  5.4° (0.5 rad/s), 43° (1.0 rad/s), 112° (1.4 rad/s); Δt = 0.001 gives 10× less at 10× cost. Roll subsidence
  τ ≈ 0.03–0.045 s (estimate) needs Δt ≲ 0.003 s with Euler but is fine at 0.01 s with RK4; a stiff cable may
  set a tighter limit. Details: `SIM_MODEL_NOTES.md` §2.5.
- **Dropping D_ω ω^B from eq. 12**, since rate damping is already in C_passive (`SIM_MODEL_NOTES.md` §1.3); and the
  paper's inconsistent sign of D_ω (Sec. II D_ω ⪯ 0 vs. Sec. III D_ω ⪰ 0).
- **FRD→FLU sign conversion of B&M data.** The rule we followed for the moment model (`SIM_MODEL_NOTES.md` §1.3b):
  in FLU, p stays and q, r flip; C_ℓ stays and C_m, C_n flip; α, β and the deflections stay (we keep B&M's physical
  deflection definitions: elevator trailing edge down, rudder trailing edge left, δ_a = ½(left − right)); so a term
  flips if exactly one of (its moment axis, its variable) flips. Resulting values: Part C, C.4b. Also **I_xz: B&M's
  −J_xz entry becomes +0.1204 in FLU** (§2.2). α and β need no flip (§0.2). Parameter source: the mavsim repository,
  https://github.com/randybeard/mavsim_public (`mavsim_python/parameters/aerosonde_parameters.py`).
- **Aircraft–load coupling scheme**: simultaneous (explicit Euler) vs. sequential/staggered, and stability with a
  stiff cable spring (§7.1).
- **Force decomposition with the full B&M model**: B&M's stability-frame lift/drag and body-axis side force vs. the
  paper's eq. 7 directions; they differ only for β ≠ 0 (paper's "Remark (Lift definition)"; `SIM_MODEL_NOTES.md`
  §3.5).
- **Validation strategy** (added 2026-12-03): who supplies T(t), u(t) in the forward sim (open loop drifts; trim
  from the inverse map?); which tests count as validation; can we compare against the book's simulator (mavsim,
  §7.1b)?
- **Expected tether complexity** (added 2026-12-03): stiff spring-damper, constraint, or more (mass, sag)? Forward,
  the tension becomes an output (§7.1). Decides the coupling scheme above.
- **Airframe, briefly** (added 2026-12-03): conventional tail vs. X8; Aerosonde (~11 kg, 0.55 m²) vs. the paper's
  2 kg / 0.25 m². Only a parameter switch for us (another dict in `params.py`).
- **Cable length and system sizing** (added 2026-12-10; full reasoning in `SIM_MODEL_NOTES.md` §0.5): the minimum
  circle is set by the stall speed (r ∝ V²; closed form r₀ = 2.88 (m/S)/(ρ C_L,max sin φ)), so the wing loading
  decides it; the load share μ = m_load/(N m) tightens the circle but forces faster flight; long cables cost drag
  (≈ the aircraft's own drag for 60 m), weight, slow dynamics. Our choice: L as a parameter, 30–40 m first, 60 m as
  the no-load worst case. The paper's 20 m example flies at its airframe's stall (α ≈ 16°); a realistic L for that
  airframe is ≈ 25–35 m. Questions: is this sizing logic acceptable? target load mass and number of carriers?
  bank limit? cable material, or keep it a parameter?
- **Role of the inverse controller in the final system** (added 2026-12-10; details §8.0 item 5): end-to-end RL on
  T, u; the paper's inverse map under a trajectory-space search (transparent but restricted to β = 0,
  quasi-steady, pre-stall); or a less restricted inverse map with explicit validity bounds (our recommendation).
- **τ_prop needed?** (added 2026-12-03): propeller reaction torque is 0 now; modelling it needs a propeller model
  tied to T (§7.1).

- Why periodic? In the paper it follows from defining λ on S¹. Would non-periodic transitions between orbits help, e.g. when switching repertoire modes?
- ~~Which simulator (Isaac Lab/PhysX, Newton or pure Warp)?~~ Decided 2026-11-30: Warp, with Newton as the extension path (§5.4). Still open: whether Isaac Lab is used as the RL training framework.
- Which aircraft parameters and limits to assume (airspeed, bank, thrust, stall angle of attack)? Franchi & Gabellieri Appendix III gives two UAV classes with nominal values.
- Is Girardello's NLP code available to extend?
- What does "online" mean: re-planning rate, and on-board or ground compute?
- For M2.2: is there a sufficient condition like Proposition 1 for multi-harmonic λ, or only a numerical check?
- If no µ (and A) gives a feasible static orbit, then van Goor's linear family itself is too restrictive for fixed-wings. That would be a finding in its own right.

---

## 9. Implementation details (decided 2026-11-30)

Practical setup, written so an agent on the Ubuntu side (without the Windows chat history) can pick it up. The simulator model itself is specified in `codes/memory/SIM_MODEL_NOTES.md` (the reference for implementation and debugging).

### 9.1 Operating system: Ubuntu
- Development moves to **Ubuntu** (the machine dual-boots Windows and Ubuntu).
- Why: the later tooling is Linux-first (RL libraries, JAX with GPU, Isaac Lab, Docker), and university GPU clusters run Linux, so code moves there without surprises.
- Venvs built on Windows cannot be used on Ubuntu; everything is installed fresh on the Ubuntu side.

### 9.2 Disk layout: everything on D:
- Windows and Ubuntu both live on the C: disk, and the Ubuntu partition has little free space.
- So the **project, all venvs and the uv cache live on D:** (the shared NTFS drive, mounted in Ubuntu). Mount path on Ubuntu: **`/media/hisham/New Volume`** (`/dev/sda1`, ntfs3). Project root: `/media/hisham/New Volume/Masters/erasmus/FixedWingsCoopTransport_simulator`.
- Another project already has a working Linux venv on D:, so the mount supports venvs (executables, symlinks).
- **The home partition is very tight.** Even a few GB of temporary files there can break the OS. Anything that grows (caches, datasets, logs, checkpoints) goes on D:. Caches redirected so far (set in `~/.bashrc`, 2026-11-30):
  - `UV_CACHE_DIR="/media/hisham/New Volume/uv-cache"`: uv package cache.
  - `WARP_CACHE_PATH="/media/hisham/New Volume/warp-cache"`: Warp's compiled kernels. They would otherwise go to `~/.cache/warp`, and old versions are never deleted automatically. Clear with `wp.clear_kernel_cache()` or by deleting the folder.
  - `CUDA_CACHE_PATH="/media/hisham/New Volume/cuda-cache"`: the NVIDIA driver's JIT cache, which would otherwise go to `~/.nv`.
  - Check again whenever a new tool is added (pip, torch, JAX, Isaac Sim and Rerun all have their own caches in home).

### 9.3 Python environments: uv, with the cache on D:
- All venvs are created with **uv**.
- How it avoids duplicates: uv downloads and unpacks each package version once into a central cache, then **hardlinks** those files into every venv that needs the same version. Five venvs with the same torch cost about one torch on disk, and each venv stays independent.
- **Rule:** hardlinks only work within one filesystem, so the uv cache must sit on D: next to the venvs. Set `UV_CACHE_DIR` to a folder on D: (e.g. in `~/.bashrc`). If hardlinking fails, uv silently falls back to copying: nothing breaks, only the space saving is lost.
- Only identical versions are shared. If two frameworks pin different torch versions (e.g. Isaac Lab vs. the RL/Newton venv), two copies are a real need, not waste.
- **The other project's existing venv** (on D:, built with pip, not uv) is not in the uv cache, so nothing can be linked to it. When this project first needs torch: `pip freeze > requirements.txt` in the old venv, rebuild it with uv from that list, delete the old venv. From then on both projects share torch from the uv cache. (Pointing one venv at another's site-packages is possible but fragile; not used.)

### 9.4 What goes in which venv
- **Simulator venv (now):** `warp-lang`, `numpy`, `matplotlib`. Small (a few hundred MB). `newton` and `rerun-sdk` (for visualisation, §9.8) are **not installed initially**; they are added when visualisation is actually needed.
- **CUDA toolkit:** not installed separately. Warp ships its own runtime and the torch wheels bundle their own CUDA libraries; only the **NVIDIA driver** is needed.
- **PyTorch:** not needed for the simulator itself, but needed once RL starts, whatever framework is chosen (policies are torch; Isaac Lab is torch throughout). Warp ↔ torch exchange is zero-copy (`wp.to_torch` / `wp.from_torch`).
- **Isaac Lab, if chosen:** its **own venv**. It pins exact Python, torch and Isaac Sim versions and is very large (tens of GB); mixing it into the simulator venv invites version conflicts.
- **Newton, if chosen:** a lighter pip install with Warp as a dependency; can join the simulator venv or get its own.
- **JAX (§7), if used:** versions to check when it comes up.

### 9.5 Python version
- Create the simulator venv with the **Python version required by the current Isaac Sim / Isaac Lab release**, so Isaac Lab stays possible without rebuilding. Newton and Warp accept recent Python versions, so they fit too.
- **Verified 2026-11-30: Python 3.12** (Isaac Lab 3.0 on Isaac Sim 6.2; Isaac Sim 5.1 and older are unsupported). The earlier belief of 3.11 was wrong. Source: [Isaac Lab installation](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html).

### 9.5.1 Current setup (done 2026-11-30)
- uv 0.13.10 in `~/.local/bin`.
- Simulator venv: `.venv` in the project root, system CPython 3.12.3, with `warp-lang 1.19.0`, `numpy`, `matplotlib`. Hardlinks from the uv cache verified on NTFS.
- **Added 2026-12-15:** `scipy 1.18.1` (`uv pip install --python .venv/bin/python scipy`), also `newton 1.8.0`, `rerun-sdk 0.45.0` earlier.
  There is no `pyproject.toml` / requirements file: nothing in git records the packages (to add one day).
- Warp sees `cuda:0` = GeForce GTX 1650 (4 GiB, sm_75), driver 580 (CUDA 13.0). Fine for learning and small batches; large batched runs need the university cluster.

### 9.6 Framework choice stays open; code is written to survive it
- The simulator is **Warp, with Newton as the extension path** (decided 2026-11-30, §5.4). Whether Isaac Lab is used as the RL training framework is still open (deferred to the RL phase).
- The dynamics modules in `SIM_MODEL_NOTES.md` are written as **Warp kernels**, which carry over to all three:
  - plain Warp: the kernels are the simulator;
  - Newton: built on Warp, our aircraft kernels plug in alongside it (the "Newton + Warp" combination in §5.3);
  - Isaac Lab: uses Warp internally and passes torch GPU tensors, so our kernels can run inside its environment step without copies.

### 9.7 Setup checklist (Ubuntu)
1. Check the NVIDIA driver: `nvidia-smi`.
2. Find the D: mount path and fill it in above (§9.2).
3. Install uv; set `UV_CACHE_DIR` to a folder on D: in `~/.bashrc`.
4. Look up the Python version Isaac Lab currently requires (§9.5).
5. Create the venv on D: with uv and that Python version; install `warp-lang numpy matplotlib`.
6. Verify: `python -c "import warp as wp; wp.init()"` should list the CUDA GPU.

### 9.8 Visualisation (discussed 2026-11-30)
Two kinds, both needed:
1. **Time plots of the states** (airspeed, α, β, attitude, thrust, cable tension): the main debugging and validation tool, e.g. our bank angle against the analytic value in the paper's spherical-parallel example.
2. **3D replay of the flight** (aircraft poses, cables, load, trajectory trails): catches sign errors at a glance and is useful for showing results.

**Tool: Newton's viewer with the Rerun back end**, plus matplotlib for static figures (reports).
- Newton's viewers share one interface with several back ends: `ViewerGL` (OpenGL window), `ViewerRerun` (Rerun, with a scrubbable timeline), `ViewerViser` (in a web browser), `ViewerUSD` (USD export, e.g. for Blender), `ViewerFile`, `ViewerRTX` (ray-traced), `ViewerNull` (draws nothing; to turn visualisation off). Visualisation code is written once; the back end can be switched.
- It has general drawing functions that **do not need a Newton model** and take Warp arrays directly, so our own Warp states can be drawn:
  - `log_mesh` + `log_instances`: register an aircraft shape once, then draw it at many poses from an array of `wp.transform` (one call for the whole batch; `log_mesh` must come first);
  - `log_lines`: cables, body axes (c, s, n), velocity or force arrows;
  - `log_points`: the load, trajectory trails;
  - `log_scalar`: numbers over time (α, airspeed, tension), shown as plots next to the 3D view in Rerun;
  - `begin_frame(time)` / `end_frame()` around each frame; in Rerun, `begin_frame(time)` sets the timeline.
- `wp.transform` uses a quaternion for orientation; our state uses R, so convert with Warp's built-in matrix-to-quaternion function.
- A simple aircraft shape (a box, or lines for the body axes c, s, n) is enough at first; a proper mesh later.

**Implemented 2026-12-08 (first version):** `codes/visualization/` (`plotting.py` moved here; `meshes.py`: a simple
aircraft from 4 boxes in body FLU axes, span/chord from the Aerosonde, to swap for a proper 3D model later; `replay.py`:
`poses_kernel` (R → quaternion by `wp.quat_from_matrix`) and `replay(p_hist, R_hist, dt, ids)`, native Rerun app,
mesh instances + body axes x red / y green / z blue). `main.py`: `plot_ids` and `replay_ids` lists of (environment,
aircraft) pairs, [] = off. Start positions: corners of a 2 km box at 1000 m, the same in every environment.
**Parked:** environments overlap in the replay (same start corners, they never interact): tell them apart, e.g. a
colour per environment.
Camera follow: each aircraft is its own entity (`/aircraft/env{e}_ac{j}`); select it and use the 3D view's eye
tracking option in the Rerun app (works, 2026-12-08; double-click alone may only focus once). From code: `rrb.EyeControls3D(tracking_entity=...)` if needed.

**Setup:** visualise from recorded data, not inside the batched run. The simulator runs thousands of environments on the GPU and stores the states of a few selected ones; those are replayed afterwards. Rendering then never slows the simulation, and the simulator code stays clean.

**Caveat:** these method signatures were read from the Rerun back end's source on Newton's main branch (2026-11-30); the official docs list only the classes, and the shared base class was not fully checked. Newton's API is still changing, so confirm them against the installed version. `newton` and `rerun-sdk` are added to the simulator venv only when visualisation is actually needed, not at initial setup (§9.4).

Sources: [Newton viewer API (stable)](https://newton-physics.github.io/newton/stable/api/newton_viewer.html), [viewer_rerun.py source (main branch)](https://github.com/newton-physics/newton/blob/main/newton/_src/viewer/viewer_rerun.py).
