# Cooperative transport with non-stop fixed-wing carriers — project plan and context

Handoff document for Claude Code. It records what has been decided, what was discussed, and what is parked for later.
Last updated: 2026-11-25.

---

## 0. How to work on this project

- **Read the papers yourself, slowly, together with me.** The PDFs are in the repo (see §1). Do not summarise them in one go. We go section by section, and I want to understand where each equation comes from.
- **Never give a definition or an equation without explaining its origin or derivation.** If it is taken from a paper, say which equation and section. If it is derived, show the steps.
- **Mark anything you derive yourself** (not in the papers) as such, so we can check it together.
- **Current focus: the physics engine/simulator only** (§4, step 1). Algorithms, search methods and learning are decided later (§7). Do not start on them unless asked.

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

### 5.4 Points to keep in mind from the papers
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

## 8. Open questions

- Why periodic? In the paper it follows from defining λ on S¹. Would non-periodic transitions between orbits help, e.g. when switching repertoire modes?
- Which simulator (Isaac Lab/PhysX, Newton or pure Warp)? Batched GPU simulation is needed from M2.1 on; Simulink is mainly for quick single-trajectory checks.
- Which aircraft parameters and limits to assume (airspeed, bank, thrust, stall angle of attack)? Franchi & Gabellieri Appendix III gives two UAV classes with nominal values.
- Is Girardello's NLP code available to extend?
- What does "online" mean: re-planning rate, and on-board or ground compute?
- For M2.2: is there a sufficient condition like Proposition 1 for multi-harmonic λ, or only a numerical check?
- If no µ (and A) gives a feasible static orbit, then van Goor's linear family itself is too restrictive for fixed-wings. That would be a finding in its own right.
