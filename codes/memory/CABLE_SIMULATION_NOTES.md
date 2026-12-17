# Cable simulation with Newton: experiments, findings, open options (2026-12-10 / 12-11)

**⚠ START HERE: §13 explains the whole cable + coupling part from zero (to revisit and dissect later, user 2026-12-12).**

Status of §1–11: **exploratory.** Nothing here is a decision unless marked "agreed". Written 2026-12-11 at the user's
request: everything, including the wrong hypotheses. Related: `SIM_MODEL_NOTES.md` §0.5 (cable sizing), §0.6 (first
experiment, API lessons, cable breaking/thickness, VBD intro); `PROJECT_PLAN.md` §8.0 item 2c.
Marked **(mine)** = my own derivation or estimate, not from a source.

---

## 1. Goal and why Newton

- Goal: a tether between each carrier and the load whose **forces** feed our Warp dynamics (aircraft and load in
  our RK4 kernel), and whose **state** (shape) serves collisions (cable–ground, cable–aircraft, cable–cable),
  rendering, slack detection.
- Reason for Newton's cable (user, 2026-12-11): **sag / slack matters**; an RL agent will likely exploit motions
  involving sagging cables, so a straight-line cable model is not enough. Newton's rod has mass, gravity, sag,
  waves, collisions.
- The professor suggested Newton cables (2026-12-03). The professor's earlier work (Simulink, reviewed by the user
  2026-12-11) uses a **massless spring**: T = k (d − L₀) from the distance d between drone and load attachment
  points; T feeds the drone and load dynamics. (Whether it has the max(0, ·) slack cutoff: to check in the model.)

## 2. Setup used in the experiments

- Cable: Dyneema-like, d = 3 mm, ρ = 970 kg/m³, E = 100 GPa (my first values; sourced SK78 values in
  `SIM_MODEL_NOTES.md` §0.5 symbols: E ≈ 110–114 GPa fibre, density 970 kg/m³), EA ≈ 7.07 × 10⁵ N; L = 30 m;
  mass 0.206 kg (≈ 0.0069 kg/m).
- Newton 1.8 rod (`add_rod`): chain of rigid capsule segments + rod joints (springs for stretch, shear, bend,
  twist); solver **VBD** (`SolverVBD`), Δt = 0.01 s, 10 substeps, 20 iterations unless stated.
- Loads/ends: 10 kg sphere on a ball joint (exp 1–1e); kinematic anchors (exp 1–1f); kinematic **end segments**
  (exp 1g onwards).
- Tension readout: solver's joint reaction `solver.joint_lambda_lin` (λ) unless stated.

## 3. The experiments, in order (scripts in `codes/experiments/`)

**Exp 1, `cable_exp1_hang.py`: static hanging cable.** Anchor (kinematic) at z = 0, 30 segments, 10 kg load at
z ≈ −30.2, per-joint stiffness EA/ℓ_seg, ball joints at both ends.
- Stable, settles in ≈ 5 s. Load z = −30.207 (expected −30.204); stretch 4.5 mm (expected 4.2).
- Tension top → bottom: **116 → 106 N** (20 it.), **96 → 86 N** (100 it.); expected 100.1 → 98.2 N.
- Top ball-joint gap ≈ 1 mm at 100 N. Wall time 7.6 ms/step (20 it.), 39 ms (100 it.), no CUDA graph.

**Exp 1b, `cable_exp1b_sweep.py`: sweep (iterations, segments, load, substeps), load far from the origin.**
Nonsense: every case frozen with v = 0 exactly; 200 iterations identical to 20; 40 substeps → top ≈ 4 N, load not
moving at all (z = −30.2000). → led to the float32 finding (§4.1).

**Exp 1c (scratch): load moved to the origin, anchor at +30.2 m, 20 s runs.**
| segments | substeps | top error | bottom |
|---|---|---|---|
| 30 | 10 | +7.3 % | exact |
| 10 | 10 | +1.0 % | exact |
| 30 | 40 | +4.0 % | exact |
| 10 | 40 | −0.9 % | exact |
| 30 | 40, 60 it. | +4.4 % | exact |
Side: 10 substeps damp oscillations within ≈ 5 s; with 40 substeps the cable swings much longer (VBD's implicit
Euler removes energy numerically; all dampings were 0). User: 40 substeps not worth 4× cost for ≈ 1 % → stay at 10.

**Exp 1d (scratch): excess tension profile (30 seg).** Excess over static grows steadily bottom → top
(0.1 → 7.3 N, ≈ 0.25 N/joint). Shear stiffness ≈ 0 → NaN (shear stiffness needed for stability).

**Exp 1e, `cable_exp1e_force.py`: force from Newton's laws on everything below the anchor,
F_anchor = Σ m_i (a_i − g)** (a_i by central differences of velocities). Static settle, then anchor moved
z = Z0 + A(1 − cos ωτ), A = 0.5 m, ω = 2 rad/s (quasi-static expectation (m_load + m_cable)(g + a_anchor), 80 → 120 N).
| | λ static | Newton's laws static | λ moving (mean / max dev.) | Newton's laws moving |
|---|---|---|---|---|
| 10 seg | 101.1 N | **100.1 N** | 1.3 / 5.1 N | **0.4 / 3.5 N** |
| 30 seg | 107.4 N | **100.1 N** | 8.3 / 11.3 N | **0.44 / 3.9 N** |
(expected 100.1 N static). Bugs met: NaN when the motion started with a 0.46 m jump (sin ωt at t = 10 s) → fixed by
starting at rest (1 − cos); CUDA graph capture must not be done on states that are then replaced.

**Exp 1f, `cable_exp1f_origin.py`: both ends kinematic (ball joints), cable stretched to a known tension
(mean 100 N, exact ends 101.0 / 99.0 N); origin at top / middle / bottom.**
| end ball-joint stiffness | result |
|---|---|
| default 10⁵ N/m | −26 … −35 %, **origin has no effect** (±0.5 %) |
| 10⁷ N/m | +6 … +16 %, now origin-dependent |
| 10⁹ N/m | one end 0 N, the other +18 … +20 % (breakdown) |
Cause of −26 %: the ball joints (default `rigid_joint_linear_ke` = 10⁵ N/m, hence the 1 mm gap of exp 1) are softer
than the cable and absorb part of the imposed stretch. Cause of the breakdown: stiff joint × float32 rounding (§4).

**Exp 1g, `cable_exp1g_kinematic_ends.py`: "fix 1", no end ball joints: first and last rod segments made
kinematic (zero mass and inertia, as in Newton's cantilever example); per-joint stiffness corrected to
k = (n − 1)·EA/L (n − 1 joints in series must stretch like the whole cable; I had used n·EA/L before, 11 % too stiff
at 10 segments).**
| | origin top | origin middle | origin bottom |
|---|---|---|---|
| 10 seg, top / bottom | +0.11 / −0.51 % | **+0.02 / −0.01 %** | +0.31 / −0.05 % |
| 30 seg, top / bottom | +3.1 / −3.8 % | +4.6 / −4.0 % | +3.3 / −3.5 % |
→ fix 1 works at 10 segments; the midpoint origin is best (agreed by the user). 30 segments still 3–4 % off.

**Diagnostic (scratch), 30 seg, origin middle, top − bottom (exact 1.89 N):** baseline 10.43; **gravity 0 → 0.65
(exact 0)**; 60 it. 11.08; 200 it. 9.77; 40 substeps 8.47; `rigid_avbd_gamma` = 1.0 and `rigid_avbd_joint_alpha` = 0:
no change; 10 seg 1.65 (exact 1.62). Mean of both ends always ≈ correct (100.0–100.35 N).

**Exp 1h, `cable_exp1h_segment_sweep.py`: segment count 5 … 50 (same stretched test, origin middle).**
| n | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|
| (top − bottom)/exact | 1.02 | 1.02 | 1.57 | 2.82 | 4.06 | 5.52 | 5.21 | 7.13 | 9.20 | 10.76 |
Exact up to 10, then growing. The excess per joint grows with n (0.06 → 0.45 N) while each segment gets lighter.

**Exp 2, `cable_exp2_catenary.py`: sagging cable vs the exact catenary.** Free cable L = 30 m between two
kinematic end segments, span S = 20 m, initialised on the catenary. Exact: L = 2a sinh(S/2a) → a = 6.165 m; sag
10.053 m; end tension T_end = μ g √(a² + (L/2)²) ≈ 1.09 N (vertical part W/2 = 1.01 N, horizontal H = μ g a = 0.42 N).
Setup need: a floor on each segment's inertia about its own axis (1e-6; thin capsule, twist free → singular → NaN
for ≥ 10 segments).
| free seg | max shape error | λ end tension | error |
|---|---|---|---|
| 5 | 2.5 cm | 1.10 N | +0.7 % |
| 10 | 4.4 cm | 1.17 N | +7 % |
| 15 | 3.6 cm | 1.63 N | +49 % |
| 20 | 3.4 cm | 2.36 N | +116 % |
| 30 | 4.8 cm | 5.14 N | +371 % |
| 50 | 5.0 cm | 12.95 N | +1083 % |
**Shape correct for all n; forces wrong beyond ≈ 10 segments.** (The "exact sag" column of the run was at the
segment centres, which sit above the curve: 9.36 m at 5 seg → 10.04 m at 50; the real cable's sag is 10.053 m for
all. With few segments a chain of straight pieces represents the curve poorly: discretisation error, user's point.)

**Exp 2b, `cable_exp2b_readout_check.py`: four checks on the catenary.**
| case | λ L/R | A: applied F L/R | K·C L/R | D: statics L/R | exact |
|---|---|---|---|---|---|
| 10 seg | 1.16/1.18 | 1.21/1.21 | 1.21/1.21 | 1.11/1.12 | 1.09 |
| 30 seg | 5.16/5.13 | 5.44/5.13 | 5.45/5.13 | 1.10/1.10 | 1.09 |
| 50 seg | 13.1/12.8 | 13.1/12.6 | 13.2/12.6 | 1.07/1.12 | 1.09 |
| 30 seg, E/100 | 1.10/1.10 | 1.09/1.10 | 1.09/1.10 | 1.10/1.10 | 1.09 |
| 50 seg, E/100 | 1.11/1.11 | 1.11/1.11 | 1.11/1.11 | 1.10/1.10 | 1.09 |
| 30 seg, +100 m | 6.9/6.5 | 5.8/6.0 | 5.8/6.0 | 1.13/1.04 | 1.09 |
| 10 seg, +100 m | 3.2/3.0 | 3.7/3.8 | 3.7/3.8 | 1.06/1.16 | 1.09 |
A: the force the solver applies, recomputed from its internals (F = k_eff·C + s·λ, see §5). D: statics readout
(§6.3). → λ ≈ applied force ≈ K·C: the solver applies what it reports, and that force is wrong. Softer cable →
exact. Further from the origin → worse. D is right near the origin (≈ 2 %), 4–6 % off at 100 m.

## 4. The problem, nailed down (mine; confirmed by exp 1b, 1f, 2b)

**4.1 Heavy body far from the origin (exp 1b).** Positions are float32; near distance x the spacing is
ulp(x) ≈ 6 × 10⁻⁸ · x (1.9 µm at 30 m, 61 µm at 1000 m, 122 µm at 2000 m). A body of mass m with net force F moves
≈ h² F/m per substep h; if that is below ulp(x), it cannot move and stays out of balance. Hidden force
**F_hidden ≈ m · ulp(x) / h²**. Checks (10 kg load): z 30 m, h 1 ms → 19 N (measured +7…16 %); z 15 m, h 0.5 ms →
38 N (+36…43 %); z 15 m, h 0.25 ms → 153 N (+133…138 %, load frozen); load at z ≈ 0 → bottom exact. More substeps
make it worse (∝ 1/h²). At world coordinates (aircraft at 1000 m) a 10 kg load would hide 600–1200 N → Newton needs
a local origin (floating origin).

**4.2 Stiff cable, low tension (exp 1f, 1h, 2, 2b): the remaining problem.**
1. Only the joints stretch: T = k·δ, k = (n − 1)·EA/L ≈ n·EA/L.
2. δ = T/k is tiny: taut 100 N → 470 µm (10 seg) / 87 µm (50 seg); **sag 1 N → 4.7 µm / 0.9 µm**.
3. δ is a difference of two float32 positions measured from the origin → resolved only to ≈ ulp(x) ≈ 1 µm at 15 m.
4. VBD moves a segment by Δx ≈ F_unbalanced / (≈ 2k); below ulp it cannot move → the solver stops anywhere within
   ≈ 1 ulp of equilibrium, with a joint-force error up to **ΔT ≈ k · ulp(x)**.
5. Gravity triggers it: without gravity the straight start is already in equilibrium; with gravity neighbouring
   stretches must differ by m_seg g / k ≈ 0.1 µm (30 seg), below float32 resolution.
6. One formula: with k ≈ n·EA/L, ulp ≈ ε·x (ε = 6 × 10⁻⁸ float32), x ≈ L/2 (midpoint origin):

   **ΔT ≈ EA · ε · (x / ℓ_seg) ≈ EA · ε · n/2** ≈ 0.02 N × n for our Dyneema.

   In strain terms: the strain to resolve is T/EA (1.4 × 10⁻⁴ taut, **1.4 × 10⁻⁶ sag**); the strain float32 can
   resolve is ε·(x/ℓ_seg) = 3 × 10⁻⁷ … 1.5 × 10⁻⁶. At sag tensions they are the same size.
7. Relative error in sag (tension ~ weight, T_sag ~ μ g L): **ΔT/T_sag ≈ EA ε / (2 ℓ_seg μ g)**: independent of L,
   set by the segment length: ≈ 10 % at ℓ_seg = 3 m (measured +7 %), 30 % at 1 m, 60 % at 0.5 m. With a fixed
   ℓ_seg for shape accuracy, a longer cable has more segments: absolute error grows with L (user's point: 90 m is
   worse), relative error stays. **Shape wants short segments, force wants long ones.**
8. Why the state is fine while the force is wrong: a 1 µm position error is invisible in the shape (10⁻⁷ of a 10 m
   sag) but is 0.2–1 N of force. The force error exists only together with a ≈ 1 ulp position error; if it moved a
   segment visibly, the solver would see and correct it (self-limiting argument, mine). In motion segments move ≫ 1
   ulp per step. **Not a guarantee** (user): RL may find situations we did not think of → tests (§8) and safeguards (§9).
9. The levers (one per term of ΔT ≈ EA·ε·(x/ℓ_seg)): EA (material), ε (number precision), x/ℓ_seg (segment count,
   distance from the origin in segment lengths, or measuring gaps relative to something nearby), T (taut is fine).

## 5. What λ is (read in Newton's source, `solvers/vbd/rigid_vbd_kernels.py`)

- Force each structural row applies (`_material_force_terms`): **F = k_eff · C + s · λ**, with C the joint residual
  (stretch/shear, parent-material frame), K the material stiffness we set, ρ an internal conditioning value
  (`_bilateral_auto_rho` = max(row support, 9K)), **k_eff = Kρ/(K + ρ) ≥ 0.9K**, **s = K/(K + ρ) ≤ 0.1**.
- λ (`joint_lambda_lin`) is the dual variable: λ ← s(λ + ρ C); fixed point λ = K·C = F. In exp 2b λ ≈ F ≈ K·C, so
  in settled cases λ is the applied force.
- Arrays: `solver.joint_rho`, `solver.joint_material_k`, `solver.joint_constraint_start` (row c_start = stretch,
  c_start + 1 = shear, + 2 bend, + 3 twist); λ_lin stored in the parent-material frame [shear_x, shear_y, stretch_z].
- VBD does **not** populate Newton's joint-force output `body_parent_f` (comment in the code). VBD is the only Newton
  solver that simulates rods (XPBD treats ROD like FREE, i.e. no constraint; semi-implicit and Featherstone reject it).
- Newton's examples/tests: all analytic cable checks run with gravity 0; the only sag test (`test_cable.py`,
  "pinned chain should sag under gravity while remaining numerically stable") checks only "moved down, stayed within
  ±2 L". No force or shape is validated under gravity.

## 6. Ideas and options (none decided unless marked)

**6.1 Per-cable floating origin (agreed as the working setup).** Each cable its own Newton world, origin at the
cable's midpoint, re-centred each step; heavy bodies never far from the origin. Every point within L/2.

**6.2 Kinematic end segments instead of end ball joints ("fix 1", verified exp 1g).** We drive the first and last
segment poses; no extra joints → no extra compliance, no stiffness window. Detail to settle: the end segments'
orientation (point them along the cable near the end, or keep them short).

**6.3 Force readouts.**
- **λ (solver force):** accurate when taut (error ≈ 0.02 N × n, absolute); poor in sag.
- **D, statics readout:** a cable can only pull along itself → the direction of each end force = the direction of
  the adjacent free segment (t_L, t_R, from positions); magnitudes from Newton's laws on the free cable,
  F_L + F_R = Σ m_i (a_i − g) (3 equations, 2 unknowns, least squares). Exact in static sag (exp 2b: ≈ 2 %).
  **Fails for a straight taut cable** (t_L ∥ t_R: only the difference is determined).
- **Combine λ and D** in one weighted least squares (weights from their known errors: λ ≈ k·ulp, D degrades as the
  ends become parallel) → smooth across taut/sag, no threshold. Proposed, not tested.
- Mean of the two λ's: works in the taut stretched test (mean ≈ right, split wrong) but **fails in sag** (both λ
  too high). Dropped.

**6.4 Two cables per tether (user's idea, 2026-12-11):** a coarse **force cable** (3–5 segments: ΔT ≈ 0.06–0.1 N;
5 seg catenary +0.7 % static) feeding the dynamics, and a fine **shape cable** (15–30+ segments) only for
collisions and rendering; same ends each step; the fine one never feeds back. Drag must act on the force cable.
Uses of the state: forces (force cable), drag (force cable), collisions and rendering (shape cable), slack detection
(either, or from d vs L₀), RL observations (either). Open: is the fine cable needed at all (5-segment polyline misses
the curve by ≈ 0.7 m on a 10 m sag)? Coarse cable dynamics in motion untested.

**6.5 Elastic catenary (quasi-static, from scratch each step).** Given both end positions, L₀, weight per metre,
EA → shape and both end forces; one model covers taut and sag; solved by a few Newton iterations per cable, no state,
float64 possible, cheap; standard quasi-static mooring model (Irvine, *Cable Structures*, 1981; NREL MAP++ built on
it, from memory). Gives up the cable's own dynamics (swing, waves, delay before a snap): cable assumed in equilibrium
at every instant (reasonable when the cable is light vs. what it connects and slow vs. its own ≈ 2 Hz transverse mode).

**6.6 Soft twin for forces + stiffness ratio (user's idea) – limits.** Sag: tension set by weight, independent of
EA → a soft copy gives the right force (exp 2b E/100). Taut: T = EA·stretch/L → for the same ends a 100× softer cable
gives 100× less force; T_true = (EA_true/EA_soft) T_soft holds only when the tension is purely stretch-governed; in
between no single ratio. Also Newton is a time-stepper (needs positions and velocities from the last step: inertia),
not a static solver: a twin "from scratch" each step would start at rest, needing many steps to settle and losing
the cable's motion.

**6.7 float64.** Not possible in Newton (state and VBD kernels hard-coded float32; rewriting ≈ 7000 lines of
kernels). A float64 readout on float32 state does not help (the state itself is stuck). Warp supports float64 in our
own code, but consumer GPUs run float64 ≈ 32× slower (data-centre GPUs ≈ 2×).

**6.8 Softer cable material (user's question 2026-12-11).** Rough values from memory, **not sourced**: steel
≈ 200 GPa, Dyneema/Kevlar ≈ 70–110 GPa, polyester ≈ 10 GPa, nylon ≈ 2–4 GPa. A nylon-like tether makes ΔT
≈ 30–50× smaller (≈ 0.005 N at 10 segments); physically real (stretch ≈ 15 cm over 30 m at 100 N, absorbs snap loads;
stretchy tethers are used for that), but lower strength per diameter → thicker → more drag. Note: a braided rope is
less stiff than its fibre anyway (rope EA from a rope datasheet, §0.5). A design choice for the professor.
- **Sizing (2026-12-11).** Breaking load needed = T per cable × safety factor 5–10 (snap loads); T = m_load g /
  (N cos θ), N = 4, θ = 60°: 10 kg → 49 N → 0.25–0.5 kN; 50 kg → 245 N → 1.2–2.5 kN. Strength ∝ d². Sourced 3 mm
  rope breaking loads: Dyneema SK78 ≈ 8.4 kN minimum (Marlow D12 78); nylon cord ≈ 1.8–2.8 kN (Arthur Beale 180 kg,
  Marlow accessory cord 2.0 kN avg, Gleistein geoAccess 2.8 kN; 4 mm: 3.0–4.0 kN). Needed diameter: 0.5 kN →
  Dyneema ≈ 0.7 mm, nylon ≈ 1.6 mm; 2.5 kN → Dyneema ≈ 1.6 mm, nylon ≈ 3.5 mm. Nylon ≈ 2.2× the diameter for equal
  strength; the 3 mm Dyneema of the experiments (≈ 9 kN) is 4–30× oversized (user).
- **Key result (mine): the sag precision depends on the material only, not the diameter.** EA = E·A and μ = ρ·A both
  scale with A, so ΔT/T_sag ≈ EA ε / (2 ℓ_seg μ g) = **(E/ρ) · ε / (2 ℓ_seg g)**: the specific stiffness E/ρ.
  Dyneema (E ≈ 110 GPa fibre, sourced; ρ 970): E/ρ ≈ 1.1 × 10⁸ → ≈ 11 / 33 / 66 % at ℓ_seg = 3 / 1 / 0.5 m.
  Nylon (E ≈ 3 GPa **bulk polymer**, rope value not sourced; ρ 1140): E/ρ ≈ 2.6 × 10⁶ → ≈ 0.3 / 0.8 / 1.5 %.
  With nylon-like stiffness short segments (good shape) and accurate forces no longer conflict.
- Costs of a right-sized nylon tether (2.5 kN: 3.5 mm nylon vs 1.6 mm Dyneema): drag ∝ d → ≈ 2.2× more; ≈ 5.5×
  heavier (≈ 0.011 vs 0.002 kg/m); ≈ 0.85 % strain at 245 N (≈ 25 cm over 30 m), softens snap loads; lower bounce
  frequency of the load on the cable. Caveats: rope E differs from bulk and stretchy ropes are nonlinear (need a
  load–elongation curve); polyester (≈ 10 GPa) is the in-between option.
- **In a nutshell (user, 2026-12-11):** very stiff cables (Dyneema-like) and float32 GPU simulation do not get along
  at low tension. Note: the issue is float32, not GPUs as such (GPUs are fast in float32; float64 on consumer GPUs is
  ≈ 32× slower).
- Sources: https://shop.marlowropes.com/d12-78-3mm-white-100mr-ty0049 ;
  https://shop.marlowropes.com/content/files/datasheets/defence/datasheets%20with%20iso%2014001/accessory%20cord%202024.pdf ;
  https://gleistein.com/en/applications/safety/single-product/geoaccess-reepschnur/pdf/ ;
  https://arthurbeale.co.uk/collections/size-1-5-mm/products/braided-nylon-cord ;
  https://hallaweb.jlab.org/tech/Detectors/public_html/hall_c/experiments/nps/07-30-20/Nylon-66-Data-Sheet.pdf

**6.9 Other options discussed.**
- Massless spring (professor's model): exact tension, cheap, inside RK4; no sag shape (only the ellipsoid bound
  |P − p₁| + |P − p₂| ≤ L₀ on where a slack cable can be). User wants sag → not the plan; recorded as the professor's
  reference model to compare against.
- Own lumped-mass chain in our kernel: rejected by the user (2026-12-11: no cable physics engine from scratch).
- Newton owning the load: the load's float32 issue (4.1) and the per-cable force split come back.
- Coupling note: with the Newton cable the force is known once per our step (frozen over RK4): for a stiff spring
  that scheme has step-matrix determinant 1 + ½ ω² h² > 1 (energy growth; mine), whereas T recomputed at every RK4
  stage is stable to ω h ≲ 2.8. The slack → taut transition is where this needs testing.

## 7. Wrong hypotheses and mistakes along the way (kept on purpose)

1. **"Mass ratio"** (load 1450× a segment) as the cause of the exp 1 error: wrong; the load far from the origin was
   frozen by float32 (4.1).
2. **My per-joint stiffness EA/ℓ_seg:** wrong; n − 1 joints → (n − 1)·EA/L (exp 1g).
3. **"The origin causes the remaining error, run twice with the origin at each end" (user's idea):** at that point
   the dominant error was the soft end ball joints; the origin had no effect with default joints (exp 1f).
4. **"VBD amplifies gravity 4–5× → a Newton bug, report it":** retracted; the solver is consistent, the cause is
   float32 + stiffness (exp 2b B, C).
5. **"λ is not the force, we read the wrong variable":** retracted; λ ≈ applied force ≈ K·C (exp 2b A). The force
   applied is genuinely wrong.
6. **"Convergence / more iterations":** no; 200 iterations change nothing (stuck state, not unconverged).
7. Several unclear explanations of mine (code walkthrough, readout) — the user asked for clearer, pinpointed ones.

## 8. Tests to do (to check the ideas are not insane)

1. **D (statics readout) while the cable moves** (uses accelerations).
2. **State leakage:** the same dynamic run with the real cable and a 100× softer one; shapes should match (stretch
   differs by mm). Addresses "force wrong but state fine" in motion.
3. **Plucked taut cable** between fixed ends: fundamental f₁ = (1/2L)·√(T/μ) (≈ 2 Hz here).
4. **Load swinging on the cable:** small-amplitude pendulum period.
5. **Segment-count study for the shape** at 30, 60, 90 m (catenary and in motion): shape error vs cost.
6. **Slack → taut snap** with the once-per-step (frozen) force: stability.
7. **Coarse force cable (3/5/10 seg) vs a reference in motion** (taut swing, slack → taut), for idea 6.4.
8. **λ + D combination** on the exact cases: stretched (101.0/99.0 N), hanging load, catenary (1.09 N), moving.
9. **Runtime** with CUDA graphs for N cables × N environments.
10. If 6.5 is pursued: elastic catenary vs the Newton catenary and vs the stretched case.

## 9. Safeguards against RL exploiting numerical artefacts (proposed)

- **Runtime invariants, every step, on the GPU** (recorded/terminating like collision flags): λ vs D disagreement;
  Newton's laws per cable (reported end forces vs Σ m(a − g)); joint stretch beyond physical bounds; mechanical
  energy rising without thrust.
- **Evaluate trained policies in a reference setup** (softer cable, other segment count, smaller Δt): a policy that
  only works in the training setup exploited an artefact.
- **Randomise numerical settings during training** (segment count, Δt, small stiffness changes).

## 10. API lessons added on 2026-12-11 (see also `SIM_MODEL_NOTES.md` §0.6)

- Kinematic rod segment: set `body_mass`, `body_inv_mass`, `body_inertia`, `body_inv_inertia` to 0 in the builder.
- Thin capsule segments need an inertia floor about their own axis (we used 1e-6), else NaN (twist free).
- `newton.Rod(points, radius=...)` for a polyline initial shape; `Rod.create_straight` for straight.
- Ball-joint stiffness for VBD: `SolverVBD(..., rigid_joint_linear_ke=...)` (default 10⁵ N/m).
- `ModelBuilder(gravity=(0, 0, g_z))` needs a 3-vector.
- CUDA graphs: warm up once, then capture (capture records, does not execute); a value passed as a kernel argument
  is frozen in the graph (use device arrays for anything that changes, e.g. time); do not replace the state arrays
  after capturing.
- One loop-closing joint can stay outside the articulations if its child is already reachable.

## 11. Related work and people

- **RotorTM** (Li, Liu, Loianno; IEEE T-RO; github.com/arplaboratory/RotorTM): multi-quadrotor, massless cables,
  hybrid taut/slack with a collision (velocity jump) model at re-tensioning; payload rigid body or point mass; no drag.
  Notes that many works assume always-taut cables.
- **Zeng et al. 2025, TU Delft** (`References/zeng25a.pdf`): Isaac Lab (PhysX); 3 MAVs: cables as rigid rods (1 m)
  with ball joints; > 3 MAVs: 3 rigid segments with ball joints; **episodes terminate if any cable tension drops below
  a threshold**, plus cable–cable collision, cable angle limits, ground, MAV collision, bounding box.
- Bead-chain Kelvin–Voigt ropes in Drake (arXiv 2605.05339); lumped masses + springs with experimental validation
  (arXiv 2503.04304).
- **User's friend (Genesis), cable hanging from a multirotor, no load:** the low-tension regime (tension from the
  cable's own weight); useful for slack modelling, drag, stability, cost; questions: model type, tension readout,
  validation, time step/segments, cost, drag.

## 12a. DECISION (user, 2026-12-11): nylon-like tether for now

To get a working simulation, the tether is modelled as a **nylon-like** cable (specific stiffness E/ρ ≈ 40× lower
than Dyneema, §6.8), which removes the float32 force-precision problem. The Dyneema question is **tabled**: if a
Dyneema-like tether is wanted later, go back to the options of §6 (two cables, elastic catenary, λ + D, ...).
Material values (rope E, diameter) still to be sourced properly; diameter sized to the load (§6.8 sizing).

## 12b. Nylon checks (2026-12-11): the plain λ readout is usable

Nylon-like values: E = 3 GPa (bulk polymer, not a rope value), ρ = 1140 kg/m³, d = 2 mm; kinematic end segments,
midpoint origin, 10 substeps, 20 iterations; tension = λ at the end joints.
- **Exp 3b, `cable_exp3b_nylon_stretched.py`** (exact ≈ 100.4 / 99.6 N): 10 seg ±0.01 %, 30 seg ±0.03 %, 50 seg ±0.09 %.
- **Exp 3a, `cable_exp3a_nylon_catenary.py`** (L 30 m, span 20 m, exact 0.570 N): 10 seg +0.1 % (shape 2.3 cm),
  20 seg +0.6 %, 30 seg +1.2 % (1.8 cm), 50 seg +5.8 % (0.9 cm). Predicted by §6.8 formula: 0.3 / 0.6 / 0.9 / 1.5 %;
  agrees up to 30 seg, 50 seg (0.6 m segments) worse than predicted.
- **Exp 3c, `cable_exp3c_nylon_90m.py`: 1 m segments, 30 m vs 90 m.** Catenary (span = 2/3 L): 30 m / 30 seg +1.23 %
  (shape 1.75 cm on a 10 m sag); **90 m / 90 seg −1.22 %** (shape 3.0 cm on a 30 m sag), exact 1.712 N. Stretched
  (100 N): 30 m ±0.03 %, 90 m ±0.24 %. **The error does not grow with length at 1 m segments.**
- **Agreed (user, 2026-12-11): 1 m segments** (n = L / 1 m), λ as the readout with the nylon-like tether.

## 12c. Next steps (agreed 2026-12-11)

1. **Load dynamics in our kernel:** the load as a 6-DoF rigid body (like the aircraft), cable attachment points
   away from its CoM. Physics: design point by point with the user.
2. **Coupling loop**, once per 0.01 s step: our RK4 moves aircraft and load with the cable forces from the last step
   → write the end-segment poses into Newton (moved gradually over the substeps) → Newton steps the cables (CUDA
   graph) → read λ at the end joints; per-cable midpoint origin re-centred each step.
3. TABLED until 1–2 are done (user will look at them then): the stability test of the loop (slack → taut snap with
   the force frozen over our step, §6.9), then cable drag, collision capsules, slack and break flags.

## 12d. Coupling loop design (point by point, started 2026-12-12)

Step 1 of §12c (load dynamics) is done: `SIM_MODEL_NOTES.md` §0.7, `codes/sim/load.py`.

**Point 1, order within one step (agreed 2026-12-12).** x^k = carrier and load states at time k, f^k = cable end
forces at time k, computed from the positions at time k.
1. `carrier_step` with x^k, f^k → carriers at k+1;
2. `load_step` with x^k and the **same** f^k → load at k+1 (so the order of 1 and 2 does not matter);
3. new cable end positions from the new carrier and load states;
4. Newton advances the cables k → k+1; read f^(k+1) from λ;
5. collision check on the new state.

Carriers and load use forces of their own time level (professor's requirement, `PROJECT_PLAN.md` §8.0 item 5). f^k is
held over the four RK4 stages; the effect on stability is to be seen in the first test (§6.9, §12c item 3).

**Start-up, once before t = 0 (agreed 2026-12-12).** The user gives only the initial states of carriers and load. The
cable's free segments have mass, so Newton also needs a position and velocity for each of them:
1. place each cable between its two ends; 2. hold the ends still and run only the cables until they settle;
3. give each segment a velocity interpolated between its ends, v(s) = v_load-end + (s/L)(v_carrier-end − v_load-end)
(otherwise a flying carrier yanks a cable at rest: false tension spike, up to ≈ EA·V/c = 145 N at 25 m/s along the
cable, c = √(E/ρ); mine); 4. read f⁰ and start the loop. Only a first guess for a sagging cable: a small transient
remains.

**Point 2, carrier end (agreed 2026-12-12).** The cable attaches at the carrier's **CoM**: the cable force enters the
carrier as `f_ext` = −f, no torque. PARKED: an attachment point away from the CoM (adds the torque b_a × Rᵀf through
`tau_ext`), to come back to for more accuracy (`PROJECT_PLAN.md` §8.0 item 2f).

**Point 3, holding and moving the cable ends (agreed 2026-12-12).** Newton only lets us set the pose of a whole segment,
so each end gets an extra kinematic segment, a **holder**, 0.1 m long, always pointing up, never rotating; its inner
tip sits on the attachment point (a_i on the load, the CoM of the carrier). The load's holder sits just below its
attachment point (inside the load), the carrier's just above (inside the carrier), so a vertical cable does not fold
back on itself. The full cable length is free (n segments of
1 m), joined by n + 1 joints: k_joint = (n + 1)·EA/L. No bending stiffness at the joint, so the cable pivots freely at
the tip. (Exp 1g, 3b: the first and last segments themselves were held; exp 2, 3a: extra full-length end segments.)
- Exp 4A, `cable_exp4_holders.py` (catenary, exact 0.570 N): holder direction has no effect: +0.4 … +0.6 %, shape
  0.8–2.0 cm for horizontal, up, sideways, mixed, and up with 0.1 m.
- Path over the 10 substeps: cubic through position and velocity at k and k+1 (point 3b).
- Exp 4B: cable stretched to 100 N, both ends moved together (constant length, so ≈ constant tension; peak 14 m/s²),
  tension error rms / max: jump in the first substep 31.9 / 44.3 N; straight line 0.24 / 0.61 N; cubic 0.05 / 0.50 N.

**Point 3b, the cubic path in detail (agreed 2026-12-12).**
- *Why a path is needed.* Our RK4 gives the attachment point only at t_k and t_{k+1} (0.01 s apart); Newton does 10
  substeps of h = 0.001 s in between and needs the holder's position and velocity at each one.
- *Known at both ends of the step:* position and velocity of the attachment point.
  Carrier: p_k, v_k, p_{k+1}, v_{k+1} directly (attachment = CoM). Load, attachment i: a_i = p_L + R_L b_i and
  ȧ_i = v_L + R_L (ω_L × b_i), evaluated with the load state at k and at k+1.
- *Derivation.* s = (t − t_k)/Δt ∈ [0, 1]. Take p(s) = c₀ + c₁ s + c₂ s² + c₃ s³ (4 coefficients, 4 conditions). Since
  dp/dt = (1/Δt) dp/ds, the conditions are p(0) = p_k, p′(0) = Δt v_k, p(1) = p_{k+1}, p′(1) = Δt v_{k+1}:
  - c₀ = p_k, c₁ = Δt v_k;
  - c₀ + c₁ + c₂ + c₃ = p_{k+1} and c₁ + 2c₂ + 3c₃ = Δt v_{k+1} →
    c₂ = 3(p_{k+1} − p_k) − Δt (2v_k + v_{k+1}), c₃ = −2(p_{k+1} − p_k) + Δt (v_k + v_{k+1}).
- *Collected by known quantity* (the standard cubic Hermite form, as coded):
  - **p(s) = (2s³ − 3s² + 1) p_k + (s³ − 2s² + s) Δt v_k + (3s² − 2s³) p_{k+1} + (s³ − s²) Δt v_{k+1}**
  - velocity, its time derivative:
    **v(s) = (6s² − 6s)/Δt · (p_k − p_{k+1}) + (3s² − 4s + 1) v_k + (3s² − 2s) v_{k+1}**
- *Use.* At substep i = 0 … 9, s = (i + 1)/10: where the holder must be at the END of that substep (s = 1 at the last:
  the holder ends exactly at p_{k+1} with v_{k+1}). Before each `solver.step` we write into the substep's input state:
  body_q of the holder = (p(s) + tip offset, constant orientation), body_qd = (v(s), 0). Tip offset = from the
  attachment point to the holder's centre (Newton's body origin) = (0, 0, −0.05) m at the load, (0, 0, +0.05) m at the
  carrier (0.1 m holders).
  Newton does not move kinematic bodies itself.
- *Example.* Speed 25.0 → 25.1 m/s over the step (constant 10 m/s²), p_{k+1} − p_k = 0.2505 m. At s = ½ the weights are
  ½, Δt/8, ½, −Δt/8: p = 0.12525 + (0.01/8)(25.0 − 25.1) = 0.125125 m, equal to 25·0.005 + ½·10·0.005². (Exact for
  constant acceleration.) A straight line gives 0.12525 m, and a constant 25.05 m/s that jumps at the next step.
- *Why the velocity must not jump:* a sudden axial change Δv at a cable end sends a tension step ≈ EA·Δv/c along the
  cable (c = √(E/ρ) ≈ 1620 m/s, EA/c ≈ 5.8 N per m/s; mine).

**Point 4, moving origin, in detail (agreed 2026-12-12): re-centre every cable every step.**
- *Why.* Newton stores positions in float32; the spacing grows with the distance from the origin (≈ 0.001 mm at 15 m,
  ≈ 0.06 mm at 1000 m), and the cable's stiffness turns position errors into force errors (§4).
- *Frames.* Each cable has its own origin o (world coordinates, axes parallel to the world). Newton sees only
  **x_local = x_world − o**. The frame is only displaced, never rotated and not a moving frame in the dynamics: velocities
  (world velocities), orientations, gravity and forces are the same in both, so λ needs no correction.
- *Procedure, once per step, before the substeps*, with the new attachment points a (load end) and c (carrier end) at k+1:
  1. midpoint m = ½ (a_{k+1} + c_{k+1}); shift Δ = m − o_old;
  2. o_new = o_old + Δ;
  3. for every segment of this cable (free ones and holders), subtract Δ from its position in **two** arrays:
     the state's `body_q` (positions now) and the solver's `solver.body_q_prev` (positions at the previous substep);
  4. holder targets for the cubic path: BOTH p_k and p_{k+1} minus o_new (velocities unchanged).
- *Why both arrays.* VBD computes the velocity after each substep from positions, v = (x − x_prev)/h. Shifting only
  `body_q` would add a false velocity Δ/h: at 12.5 m/s midpoint speed Δ = 0.125 m per step, h = 0.001 s → 125 m/s.
  (Read in `solver_vbd.py` / `rigid_vbd_kernels.py`, Newton 1.8; to re-check if Newton is upgraded.)
- *What is not touched:* `body_qd`, orientations, λ and the joint penalties (they depend on differences between
  neighbouring segments, which the shift does not change).
- *Going back to the world* (collisions, rendering, histories): x_world = x_local + o.
- *Rounding.* Shifting every step adds one float32 rounding per step to each position (≈ 0.001 mm). Exp 5 compared it
  with shifts by whole metres only (no extra rounding): same errors, so the simple version is used.
- **Exp 5, `cable_exp5_moving_origin.py`:** whole cable flying at ≈ 25 m/s for 40 s (1 km) from 1000 m altitude, no
  drag; the tension must stay that of the cable at rest. Re-centring in a kernel, inside the CUDA graph. Error rms, first
  250 m → last 250 m:
  | origin | taut, 100 N | sagging, 0.57 N |
  |---|---|---|
  | fixed at the start | 0.14 → 1.44 N | 0.095 → 0.68 N |
  | **midpoint, every step** | **0.024 → 0.027 N** | **0.025 → 0.029 N** |
  | midpoint rounded to 1 m | 0.024 → 0.027 N | 0.025 → 0.029 N |

  The error no longer grows with distance. The remaining ≈ 0.03 N is noise around the right mean (mean error in sag
  ≈ 0.004 N); probably from the world positions of the ends, float32 at 1000 m (NOT checked). The start-up velocity of
  point 1 was used here too: no visible jerk.

**Point 5, first full test (agreed 2026-12-12).** Carriers fixed, the 10 kg load hangs from four 30 m vertical cables
(each carrier above its corner). Expected: T = m_L g/4 = 24.5 N at the load, + one cable weight (1.05 N) = 25.6 N at the
carrier; stretch T·L/(EA) ≈ 7.8 cm + ≈ 2 mm from the cable's weight; bounce period 2π√(m_L/(4EA/L)) = 0.56 s; sideways
swing ≈ 2π√(L/g) ≈ 11 s. Runs: at equilibrium; released too high (bounce = stability test); small sideways speed. Then
the 60° cone, then moving carriers. Run so far with a prototype of the loop (`cable_exp6_coupling.py`, not the final code): f⁰ 24.51 /
25.60 N on all four cables, up on the load, down on the carriers; bounce 0.56 s; swing 10.96 s.

**Point 6, velocity correction after the cable solve (agreed 2026-12-12).**
- *Problem.* With f^k held over the step the bounce grows: released 4 cm too high, amplitude 7.0, 12.7, 23 cm … 15 m over
  successive 2 s windows (doubling every ≈ 2.3 s; predicted by §6.9: growth per step ≈ ω²Δt²/4). Going down, the old force is too weak
  (too little braking); coming up, it is too strong (too much push): both add speed. Newton's joint damping of 100 N·s/m did not stop it (10 m;
  but see point 7: that damping never reached the load).
- *Fix.* RK4 used f^k for the whole step; the cable force really went from f^k to f^(k+1), average ≈ (f^k + f^(k+1))/2.
  Add the missing part as soon as Newton gives f^(k+1):
  - load: v_L += (Δt/2) Σ(f_i^(k+1) − f_i^k)/m_L; ω_L += (Δt/2) I_L⁻¹ Σ b_i × R_Lᵀ(f_i^(k+1) − f_i^k), R_L at k+1;
  - carrier: v_c += (Δt/2) (f_c^(k+1) − f_c^k)/m_c (no rotation: attachment at the CoM).
  - The corrected velocities are also the ones stored in the histories and used as v_k in the next step's cubic path.
- *Nothing else to store* but the previous cable forces: v after RK4 already contains aero, thrust and gravity; the total
  is v_k + (other forces, from RK4) + (Δt/2)(f^k + f^(k+1))/m.
- *Why not the position:* its error within the step is ≈ Δt² Δf/(6m) (0.006 mm for Δf = 3.5 N, m = 10 kg), and the corrected
  scheme is already energy-neutral (below). Acceleration is not a state: recomputed from the forces every step.
- *Example* (load, total stiffness K = 4EA/L = 1257 N/m, 3.00 cm below rest, moving down at 0.3000 m/s): f^k = 37.7 N → v =
  0.2623 m/s, x = 3.28 cm → f^(k+1) = 41.2 N → average 39.5 N → v should be 0.2605 m/s; correction 0.0018 m/s.
- *Stability (mine, standard result).* One mass on a spring, a = −ω²x, z = ωΔt: x' = (1 − z²/2) x + Δt v. Without the
  correction the step matrix has determinant 1 + z²/2 > 1: grows. With it: determinant exactly 1 and trace 2 − z²; bounded
  iff |2 − z²| < 2, i.e. **ωΔt < 2** (about 3 steps per bounce). ω = √(stiffness/mass) of the oscillation, NOT the load's
  rotation speed; the flight speed does not enter. Ours: bounce, carriers fixed 11.2 rad/s (0.11), carriers free 12.4
  (0.12); load rocking 19.4 (0.19). Worse with stiffer or shorter cables or a lighter load (same cable in Dyneema, ≈ 37×
  stiffer: ≈ 1.2). Holds for an ideal spring; the cable's own waves are Newton's business (substeps).
- *Source.* Standard explicit scheme of structural dynamics: the **Newmark method with β = 0, γ = 1/2 (central
  differences)**: d_{n+1} = d_n + Δt v_n + (Δt²/2) a_n, v_{n+1} = v_n + (Δt/2)(a_n + a_{n+1}), stable for Δt ≤ 2/ω, ω the
  highest natural frequency. Sandia, Sierra/SM Theory Manual, §12 Dynamics, eqs. 12.2.2, 12.3.1, 12.3.6
  (https://www.sandia.gov/files/sierra/SM_Theory_5_30/main/dynamics.html). The same formulas are called "velocity Verlet" in
  molecular dynamics (Swope et al., J. Chem. Phys. 76, 637, 1982; cited, not read). Our velocity update is the second
  formula, split in two because a_{n+1} (the new cable force) comes only after the cable solve. Using it on top of RK4
  with a Newton cable is ours.
- *Tests (prototype, `cable_exp6_coupling.py`), with the correction:* bounce 3.98 → 3.71 cm in 20 s (carriers fixed); free carriers (simple
  point masses held up by a constant force, no aero): cable force swing 49 → 46 N in 20 s (without: 96 → 42 666 N), period
  0.508 s (expected 0.506); load rocking 1.0° → 0.74° in 10 s (without: 2.0° → 8.3°), period 0.330 s (expected 0.324); cone
  θ = 60°: 49.9 N per cable, load centred. The slow decay left is the solver's numerical damping. Not tested with aero.

**Point 7, cable damping (2026-12-12; user: switch it on, a ballpark value is enough).**
- *Source: measured nylon rope.* Weller, Davies, Vickers, Johanning, "Synthetic rope responses in the context of load
  history: Operational performance", Ocean Engineering 83 (2014) 111–124 (https://archimer.ifremer.fr/doc/00186/29677/),
  Table 7: nylon 6 parallel-strand mooring rope, 44 mm, breaking load 466 kN, sample ≈ 5 m, cycled 2–7 kN. Damping defined
  by B = E_d/(π ω X²) (their eq. 1; E_d energy lost per cycle, X displacement amplitude).
  | period [s] | EA [kN] (samples 1/2/3) | B [kN·s/m] | loss factor η = ω B ℓ/EA, ℓ = 5 m (mine) |
  |---|---|---|---|
  | 100 | 1031 / 966 / 934 | 217 / 211 / 163 | 0.066 / 0.069 / 0.055 |
  | 9 | 1185 / 1135 / 1090 | 20.6 / 19.7 / 16.0 | 0.061 / 0.061 / 0.051 |
  | 3 | 1346 / 1225 / 1205 | 7.2 / 6.7 / 5.6 | 0.056 / 0.057 / 0.049 |

  η hardly changes with the period (B drops as 1/ω): **η ≈ 0.055, i.e. damping ratio ζ = η/2 ≈ 2.8 %**.
- *Our value (mine).* Viscous damper in parallel with the spring, c = τ k, with η = ω τ. Matched at our load bounce, ω ≈
  12.4 rad/s: **τ = 0.056/12.4 ≈ 0.0045 s**. Per joint c_joint = τ k_joint ≈ 44 N·s/m; whole cable τ EA/L ≈ 1.4 N·s/m.
  Same order as the group's cable (van Goor et al., §IV: 700 N/m, 1 N·s/m → τ = 0.0014 s).
  Ballpark only: another, much thicker rope, at 0.3 Hz and below (ours ≈ 2–3 Hz); a viscous damper matches η at one
  frequency only; sample length approximate.
- *Where it is applied: in OUR force readout, not in Newton* (`stretch_damping` stays 0):
  **f = λ (rotated to world) + c_joint · (velocity of the joint's child anchor − parent anchor)**, at both end joints.
  Two reasons:
  1. Newton's damping force is separate from λ (`evaluate_rod_stretch_shear_force_hessian`: ψ = k u + λ + c (u − u_prev)/h).
     Reading λ alone, the load never feels it: bounce decay 0.011 /s instead of 0.283 /s. (So the "damping 30 / 100"
     comparisons of point 6 show only the cable's internal damping.)
  2. Newton's damping spoils the tension: sagging cable 0.76 N instead of 0.571 N (+33 %), taut ± 0.15 N. Probably the
     float32 effect of §4: the damper adds c/h = 44 000 N/m to the joint's 9 700 N/m, so even smaller moves are lost
     (not tested further).
- *Result (`cable_exp6_coupling.py`, `cable_exp7_damping_readout.py`):* bounce decay 0.297 /s (expected ζω = τω²/2 = 0.283 + 0.004 solver); rest tensions 24.52 /
  25.61 N; free carriers 47 → 2.5 N in 10 s; sagging cable mean right (0.571 N at rest). Cost: more noise in the force when
  flying at 1000 m altitude: ≈ 0.1 N (sag) to 0.16 N (taut) rms, instead of 0.03 N.
- ⚠ **Same paper, stiffness:** EA/(outer cross-section) = 0.8–0.9 GPa at low load (Table 7), up to ≈ 3.1 GPa at the
  highest mean loads (EA 4754 kN): a real nylon rope is up to ≈ 3× softer than our bulk E = 3 GPa at low load. PARKED
  (user, 2026-12-12): keep 3 GPa, decide with the material sourcing.

## 12e. First runs with the real carriers: findings (2026-12-13)

Test G in `main.py`: 4 Aerosondes + load, all along +x at 38.1 m/s, fixed thrust and zero deflections (**no control**).

**1. Cables at 30°: the carriers are pulled together and crash** (4.90 s small load, 5.49 s wide load). Not a bug: the inward
pull T sin 30° = 14 N (10 N sideways → 0.91 m/s² on 11 kg) has nothing against it; 10 m to go → √(2·10/0.91) ≈ 4.7 s. The
rear pair is pulled forward (faster, higher, cables stay tight), the front pair backward. To hold position a carrier
would have to bank outward by ≈ 6° (atan 14/133), which needs a controller.

**2. Cables vertical, wide load: flies, but the carriers start bobbing on their cables.** The two diagonal pairs move up
and down against each other at 0.70 Hz; the amplitude grows at ≈ 0.15–0.20 /s from noise, visible after ≈ 25 s, and
stops growing after ≈ 40 s at tensions between 0 and ≈ 54 N.
- *Not the frozen-force problem of §12d point 6:* same kind of growth (0.15 vs 0.20 /s) with half the time step, where that
  error would give half the rate; and that error is corrected.
- *It is in the aircraft model + spring (mine).* Linear model of one carrier (height z, climb speed w, nose-up angle θ, pitch
  rate q; γ = w/V the path angle, α = θ − γ) with the cable as a spring k = EA/L and damper c = τk:
  m ẇ = L_α α + L_q q − k z − c w; J_y q̇ = M_α α + M_q q, with the B&M coefficients at 38.5 m/s.
  Result: **+0.145 /s at 0.76 Hz** (measured 0.15–0.20 /s, 0.70 Hz). Without the cable: stable.
- *Mechanism.* An aircraft points its nose into the airflow like a weather vane. While it bobs, the nose follows the path but,
  because of its pitch inertia, swings ≈ 8 % too far (θ/γ = 1.08 in the model). So on the way up the nose is a little too
  high and the lift pushes up a little more; on the way down the reverse: the lift pushes along with the motion every
  time, like pushing a swing. The energy comes from the airflow (the thrust).
- *Why the cable damping does not stop it:* it does take energy out, but too little: lift feeds +0.23 /s, cable damping
  (2.8 %) removes 0.06 /s, net ≈ +0.15 /s. Point 6 fixed a numerical error, point 7 added the rope's small real damping; this
  is a third, different thing: physics of our aircraft model.
- *What changes it (linear model):* softer cable: 0.05 /s at E = 1 GPa, 0.016 at 0.3 GPa; pitch damping C_mq × 2 → stable
  (−0.07 /s); slower flight → worse (0.23 /s at 20 m/s).
- *Is it real?* Unknown. B&M leaves out the pitch damping from the changing angle of attack (C_mα̇, downwash delay at the
  tail; from memory, not sourced), which would add damping; and no control loop is active. To check with the benchmark
  airframe and once the carriers are controlled.

**3. The cable model can push: clamped (user, 2026-12-13).** In strong bobbing one cable end reached −12 N. A real cable
cannot push; our chain of 1 m sticks needs a moment to fold, and pushes until then. Fix in `read_forces`: if the end force
points against the cable direction (load → carrier = axis of the end segment), it is set to **zero** on the load and on the
carrier (`pull_only`). Applied to the total force λ + damping. With it, 90 s of test G: minimum exactly 0, all 7 cases of
`cable_test.py` unchanged.
- What the clamp does not do: inside Newton the stiff chain still pushes for a moment before folding, so the cable's own
  shape in those instants is not realistic. Slack → taut still needs its own test.

**4. Test "H": climb and bank (2026-12-13).** Same start as G (vertical cables, wide load); ALL carriers get the same commands
at the same time, so they fly parallel paths and keep their spacing without control. Runs on a copy, 24 s, no crash:
| commands | result |
|---|---|
| thrust × 2 from 1 s | climb in waves (aircraft's slow phugoid motion): climb rate 0 → 11 m/s at 12 s → 2 m/s at 22 s; load lags up to ≈ 18° behind |
| + aileron 0.05 rad, 5–6 s | bank 32° at 6 s, growing by itself to 57° at 24 s (spiral, nobody levels the wings); load swings out to **75°** at 10.4 s, then 32–75°; tensions 23–62 N; spacing 4.1–5.4 m |
| + aileron 0.1 rad and elevator −0.03 rad | bank 72°; load swings ABOVE the carriers (132°), cables slack and snapping, peaks 409 N: spectacular, not to be trusted |
- Check of the swing: steady turn, tan θ = V·(turn rate)/g → 52° (14–24 s average); simulated average 57°. Plausible (the turn
  is not steady, and the load flies its own circle).
- **The user's chosen version** (in `main.py`): thrust × 2 from 1 s, aileron **0.02 rad from 10 to 11 s**, `T_end = 30`: gentler,
  "this one is nice". (The comment on that line still says 5–6 s.)
- How to edit: `T_sched[start:end]`, `u_sched[start:end, :, i]` with i = 0 aileron, 1 elevator, 2 rudder; step = seconds/Δt.

**5. Replay (2026-12-13, typed by the user).** Load = orange box, cables = yellow lines through 32 points each
(`CableSim.shape()`, recorded every `replay_every` = 10 steps). The drawn cable ends are within 5 cm of the bodies (half a
holder). Crashed environments: last shape kept, moved to where the load stopped (up to ≈ 0.6 m from the carriers).
User: cables "look very rigid": expected while taut (8 cm stretch on 30 m; a tension of 25 N against 1 N of weight leaves
almost no sag); sag appears only near slack.

## 12e-bis. Decisions 2026-12-14: dt and collisions (agreed with the user; IN the code, typed by the user)

1. **Collisions of load and cables come before drag.**
2. **dt = 0.002 s with 2 Newton substeps** (substep 1 ms, as before). Why: thin cables and fast bodies must not skip through
   each other. With the 0.1 m crash threshold a cable acts ≈ 0.2 m thick, so the safe relative speed is ≈ 0.2 / dt: 20 m/s at
   dt = 0.01, 100 m/s at 0.002 (head-on aircraft ≈ 70 m/s). Cost unchanged: 2.33 s of computing for 3 s of flight against
   2.23 s (1 environment; one Newton substep ≈ 0.7 ms dominates). dt = 0.001 rejected: twice the cost, more noise (§12f B5).
   History arrays get 5 times longer: matters for GPU memory with many environments.
3. **Load** = one kinematic box, **cables** = one capsule per free segment, in the same Newton collision model as the aircraft
   (detector only). Cable capsules: x_world = x_local + o.
4. **Every contact (d ≤ 0.1 m) is a crash, for now:** load–ground, load–aircraft, cable–ground, cable–aircraft, cable–load,
   cable–cable, and a **cable with itself**. Self-contact is not always a knot, but we do not model it accurately and
   modelling it costs too much now (user). Own reason codes.
5. **Pairs ignored** (always touching): direct neighbour segments; the last segment with its own carrier; the first with the load.
6. Cost of Newton's `collide()` with all of this, nothing touching, without our own kernels: normal launch 0.63 / 0.79 / 0.83 ms,
   CUDA graph 0.026 / 0.16 / 0.78 ms, at 1 / 64 / 512 environments. Building the model: 0.4 / 9 / 68 s (`replicate`: parked).

7. **How it is coded** (`sim/collisions.py`, `main.py`). Each environment has numbered objects: 0–3 aircraft, 4 load, 5–8 cables.
   `body_of[e, object]` = its Newton body (for a cable: its first segment, the others follow); `obj_of[body]` = the way back.
   `sync_poses_kernel`, `sync_load_kernel`, `sync_cables_kernel` write the poses, then `collide()`, then `crash_kernel`.
   Records have one column per object; `crash_reason` = number of the object that was hit, −1 = ground. `names` in main prints them.
   `check_collisions(0)` comes after the load and the cables are created.
8. **Checks (verified, 2026-12-14).** Segments placed by hand, 8 environments: cable–cable, –aircraft, –ground, –load, –itself → crash
   with the right names; 0.15 m apart → near miss 0.15 m; neighbours and normal hanging cables → nothing. Load: 0.15 m above ground
   (tilted 30°) or under an aircraft → near miss 0.15 m; 0.05 m → crash. In flight: test H 24 s no false alarm; test G with the load
   at 0.28 m → load hits ground at 0.95 s; test G at 30° → aircraft 1 and 2 at 5.49 s, as before; test H with aileron 0.1 → aircraft 0
   hits cable 3 at 13.88 s; aileron −0.2 (prototype) → aircraft 1 and 2 hit their OWN cable at 10.83 s (wing beyond 1 m from
   the attachment). Run time of 24 s of test H: ≈ 26 s with and without the cable check (1 environment, start-up included).

## 12f. Open problems and worries (state 2026-12-13, all in one place)

**A. Before and while adding drag (next task).** Orders of magnitude, mine, NOT agreed, coefficients from memory:
dynamic pressure ½ρV² at 5 / 10 / 20 / 40 m/s = 16 / 63 / 254 / 1015 Pa.
1. **⚠ The wide load is huge for its weight.** 5 × 5 × 0.2 m, 10 kg (98 N). At 40 m/s, as a solid panel: front edge
   (1 m², C_D ≈ 1) ≈ 1000 N; friction on both faces (C_f ≈ 0.005) ≈ 250 N; broadside (25 m², C_D ≈ 1.2) ≈ 30 000 N. The
   carriers' thrust is ≈ 23 N each. As a solid panel it would be blown away like a kite in tests G and H. The shape was
   chosen for geometry only (room for the wings). The aerodynamic area has to be discussed first (e.g. what the load
   really is, and at what speed it moves in the mission: the carriers circle, the load is nearly still).
2. **⚠ Cable drag is large too in straight flight:** 2 mm × 30 m, C_D ≈ 1, fully across the flow at 40 m/s ≈ 61 N per cable
   (3.8 N at 10 m/s), against a tension of ≈ 25 N and a cable weight of 1 N: the cables would trail far behind. (On the
   circular orbit the speed falls to ≈ 0 at the load: factor 1/3, §0.5 point 7 of `SIM_MODEL_NOTES.md`.)
3. So tests G and H (everything at 38 m/s) will look completely different with drag, and their thrust has to be re-estimated.
4. Where it can go in the code (checked: what exists; not designed yet): load → `load_derivatives`, evaluated at every RK4
   stage like the carriers' aero; cables → an external force on each free segment before each Newton substep (after
   `clear_forces()`); segment velocities in Newton are world velocities (the moving origin only shifts positions). Wind: the
   carriers already have a wind input `w`.
5. Drag also removes energy: it should damp the load's swing, and perhaps the bobbing (user's intuition). To test, not assumed.

**B. Problems without a solution yet.**
1. **Bobbing of the carriers on taut cables** (point 2 above): physics of our aircraft model as far as checked; whether a
   real aircraft does it is unknown. Depends on E, pitch damping, speed, control, drag. User: will think about it later.
2. **Slack → taut snap:** never tested. The chain of 1 m sticks pushes briefly before folding (only the end forces are
   clamped); peaks like 409 N are not trustworthy. RL may exploit it.
3. **No control:** without it carriers are pulled together when the cables lean (point 1), banks grow, climbs oscillate.
   Inverse controller: pending discussion with the professor.
4. **Damping set by Newton shifts the tension** (sag 0.76 instead of 0.57 N); we avoid it by adding the damping ourselves; the
   cause is probably float32, not proven (§12d point 7).
5. **Force noise from float32 world positions (PARKED by the user, 2026-12-14).** Cause now confirmed: same test H, only the
   start height changed (1000 m, spacing 0.06 mm → 8 m); the extra noise at small dt disappears. Tension at the load end:

   | dt / substeps | height | 0.05–1 s, std | 2–5 s | 5–10 s | 12–18 s | 18–24 s |
   |---|---|---|---|---|---|---|
   | 0.01 / 10 | 1000 m | 0.12 | 0.18 | 0.12 | 0.19 | 0.13 |
   | **0.002 / 2** | **1000 m** | **0.45** | **0.49** | **0.38** | **0.80** | **0.61** |
   | 0.01 / 10 | 8 m | 0.11 | 0.13 | 0.06 | 0.06 | 0.04 |
   | 0.002 / 2 | 8 m | 0.11 | 0.11 | 0.06 | 0.05 | 0.08 |

   (N; first column = total std, the others = only the part faster than 1.2 Hz, so the real slow swing is left out.)
   At dt = 0.001 / 2 substeps and 1000 m: 1.2–2.3 N before the climb, 0.12–0.14 N at 8 m. Trajectories agree: load within 4 cm
   after 24 s (dt 0.01 vs 0.002). Candidate fixes, none tested: float64 world positions of load and carriers; world
   positions relative to a local origin; something else.
   **Workaround for now (user, 2026-12-14):** tests G and H start at 100 m instead of 1000 m (spacing 0.008 mm). Test H, dt = 0.002,
   part faster than 1.2 Hz in the same five windows: 0.11 / 0.10 / 0.05 / 0.09 / 0.11 N. It avoids the problem, it does not
   fix it: it returns at high altitude, and perhaps far away horizontally with strongly leaning cables (not tested). Worry, not tested: the bobbing (B1) grows from noise, so it may
   become visible earlier with dt = 0.002.

**C. Known gaps.**
1. ~~The load and the cables are not in the collision check~~: done 2026-12-14 (§12e-bis).
2. Aircraft–aircraft detection seen working twice (tests G at 30°), never tested on purpose; tunnelling not fixed (§0.4).
3. No tension limit: a cable never breaks (§0.6 of `SIM_MODEL_NOTES.md`: to flag like a collision).
4. `build_cables` refuses a slack start.
5. Runtime of the full loop with cables not measured. `build_cables` is a Python loop over every cable: slow for thousands
   of environments (same remedy as for the collision model: `replicate`, WARP_NOTES §8).
6. After a crash Newton keeps running the frozen environment's cables: its forces are meaningless (not plotted).
7. **Small bug, not fixed (cannot happen in `main.py` since 2026-12-14: `shape()` now runs before the first check):** `CableSim.shape()` uses `self.last_shape`, which does not exist yet if an environment is already
   crashed at the very first call (carriers overlapping at t = 0) → AttributeError. Fix: create it in `__init__`.
8. Nothing here is validated against real data; material values (E, diameter, damping) are ballpark or parked.

**D. Already solved, for the record** (details §13.13): load bounce growing (late force → velocity correction); damping not felt by
the load (→ added in our readout); force error growing with distance (→ moving origin); cable pushing at its ends (→ clamp);
empty `plot_ids` crashing the load plot (→ `if with_load and plot_ids`).

## 12. Where we are (updated 2026-12-13)

**Everything below is in the code and works (verified, not validated):** load as a 6-DoF body (`sim/load.py`), 4 Newton cables
(`sim/cables.py`), coupled to the real carriers in `main.py` (tests "G" straight flight, "H" climb + bank), plots, 3D replay.
Cable setup: nylon-like (§12a), 30 m, 30 free segments of 1 m, 0.1 m holders, per-cable moving origin, 10 substeps, 20
iterations, CUDA graph, end force = λ + damping, clamped to pull only, velocity correction after the cable solve.
**Tests to show, with settings and expected results:** `DEMO_TESTS.md`.
**How to read this file:** §13 explains it all from zero; §12d holds the decisions; §12e the first flights; §12f the open
problems; §1–11 the history.
**NEXT (user, 2026-12-14): (1) drag on the load, (2) drag on the cables** (dt = 0.002 and collisions of load and cables: done,
§12e-bis). Start drag with the physics, point by point, at §12f A. Then: slack → taut test; runtime; control of the carriers.

---
---

## 13. ⚠ TO REVISIT: the whole cable and coupling part, explained from zero (written 2026-12-12)

**Why this section exists.** The user trusts the results enough to proceed, but does not follow every detail yet and
wants to come back and dissect it. This section is self-contained: read it top to bottom. §1–11 are the history (what
was tried, what was wrong), §12d is the design point by point with the decisions, this is the explanation.
**Status of everything here: verified against hand calculations, NOT validated against real cable data.**

Contents: 13.1 the problem in one page · 13.2 words used · 13.3 the cable in numbers · 13.4 the cable inside Newton ·
13.5 holders · 13.6 one full step, line by line · 13.7 the cubic path · 13.8 the moving origin · 13.9 reading the force ·
13.10 why the bounce grew, and the correction · 13.11 damping · 13.12 start-up · 13.13 everything learned, as a table ·
13.14 what is verified, what is not · 13.15 approximations and open items · 13.16 how to rerun it all ·
13.17 questions to test your own understanding

### 13.1 The problem in one page
- We have two simulators that must work together:
  - **ours** (Warp kernels, RK4, Δt = 0.01 s): carriers (`carrier_step`) and load (`load_step`). It needs the cable force.
  - **Newton** (VBD solver, 10 substeps of h = 0.001 s): the cables. It needs to know where the cable ends are.
- Each one needs what the other one computes. So they take turns: we move the bodies with the last known cable force,
  tell Newton where the cable ends went, Newton moves the cable and tells us the new force.
- Everything difficult comes from three facts:
  1. **The turn-taking:** our force is always the one from the start of the step (→ 13.10, the growing bounce).
  2. **Stiff cable + float32:** tiny position errors become force errors (→ 13.4, 13.8, 13.11).
  3. **The cable has mass:** it has its own positions and velocities, which must be started and driven smoothly
     (→ 13.5, 13.7, 13.12).

### 13.2 Words used
| word | meaning |
|---|---|
| segment | one small rigid piece (capsule) of the cable, 1 m long. 30 per cable |
| joint | the spring between two neighbouring segments. All stretch happens in the joints |
| holder | extra 0.1 m segment at each end, moved by us, never by Newton |
| kinematic body | a body Newton does not move: it has zero inverse mass; we write its pose |
| a, c | attachment points in world coordinates: **a** on the load, **c** on the carrier (= its CoM) |
| origin **o** | the world point Newton uses as (0, 0, 0) for one cable: the midpoint of a and c |
| step / substep | our Δt = 0.01 s / Newton's h = 0.001 s |
| λ (lambda) | the elastic force in a joint, as stored by Newton (`solver.joint_lambda_lin`) |
| f^k | cable end forces at time k: on the load (+) and on the carrier (−) |
| ω of a bounce | how fast something oscillates, √(stiffness/mass) [rad/s]. NOT the load's rotation speed |
| catenary | the exact shape of a hanging cable: our reference solution for sag |

### 13.3 The cable in numbers (nylon-like, `CABLE` in `sim/params.py`)
- Cross-section A = π d²/4 = 3.14 × 10⁻⁶ m² (d = 2 mm). Axial stiffness EA = 3 × 10⁹ · A = 9425 N.
- **Whole cable as a spring: k = EA/L = 314 N/m** (pull with 314 N → 1 m longer).
- Mass 0.107 kg, weight 1.05 N; one segment 3.6 g.
- Stretch at our loads: 24.5 N → 7.8 cm (vertical cables); 49 N → 15.6 cm (60° cone).
- **One joint: k_joint = (n + 1)·EA/L = 31 · 314 = 9739 N/m.** Why not EA/L: 31 joints sit one after the other, each
  carries the same force and gives 1/31 of the total stretch, so each must be 31× stiffer than the whole.
- Stretch waves travel at c = √(E/ρ) = 1622 m/s: end to end in 18.5 ms ≈ 2 of our steps. A sudden speed change Δv at an
  end creates a tension jump EA·Δv/c ≈ 5.8 N per m/s.

### 13.4 The cable inside Newton
- `build_cables` (`sim/cables.py`) lays out 32 bodies per cable, in order from the load up: load holder (body 0), 30 free
  segments (1 … 30), carrier holder (31). Between them 31 joints. All cables sit one after the other in one Newton model,
  so (first_body, first_joint) of a cable is enough to find everything.
- They do not collide with each other or anything (no contacts are passed to the solver), so cables of different
  environments can overlap in local coordinates without any effect. Cable collisions are a later topic (§12c item 3).
- Each joint is a spring in all three directions (stretch and shear, both k_joint) and free to bend and twist (bending
  stiffness 0): the cable is a chain of sticks with stretchy hinges.
- *Why the small inertia floor (1e-6):* a 2 mm thick segment has almost zero inertia about its own axis, and twisting is
  free, so the solver would divide by almost zero → NaN. The floor has no visible effect on anything else.
- VBD solves for new positions such that inertia, gravity and spring forces balance at the END of each substep (implicit:
  stable even though a stretch wave crosses 1.6 segments per substep), by 20 sweeps ("iterations") over the segments.
- **The float32 effect, the most important thing to understand.** Positions are stored with about 7 digits: near 15 m the
  smallest possible step is ≈ 10⁻⁶ m. The tension is (stiffness) × (stretch), so a joint force cannot be better than
  about k_joint × 10⁻⁶ m ≈ 0.01 N for nylon. With Dyneema (≈ 37× stiffer) ≈ 0.35 N, i.e. most of a sagging cable's
  0.5–1 N tension: that cost us a full day (§4, §7) and is why the tether is nylon-like (§12a). It also means: anything
  that makes the joints stiffer for the solver, or moves the cable away from its origin, costs force accuracy.

### 13.5 Holders
- *Why:* Newton lets us prescribe bodies, not points. To hold the cable by its end POINT we add a short body whose inner
  tip is that point.
- *Why not a ball joint to a fixed body:* tried first; its own softness (10⁵ N/m default) gave −26 … −35 % tension, and
  making it stiffer broke the solver (exp 1f).
- *Why never rotated:* the joint at the tip cannot pass a bending moment, so the cable does not feel the holder's
  direction (exp 4A: 0.4–0.6 % for five different directions).
- *Geometry:* both point along +z. Load holder: from a − 0.1 m up to a (inside the load); carrier holder: from c up to
  c + 0.1 m (inside the carrier). Body origin = its centre, hence the ∓ 0.05 m offsets.

### 13.6 One full step k → k+1, line by line
State at the start: carriers (p, v, R, ω)^k, load (p_L, v_L, R_L, ω_L)^k, cables (positions, velocities)^k, forces f^k.
1. Save f^k (needed in line 9).
2. `carrier_step`: RK4 with f^k in `f_ext` → carriers at k+1.
3. `load_step`: RK4 with f^k in `L.f_cable` → load at k+1.
4. New end points and their velocities: a = p_L + R_L b_i, ȧ = v_L + R_L (ω_L × b_i); c = p, ċ = v. The previous ones are
   kept as the start of the path.
5. Move the origin to the new midpoint; shift all positions of this cable (13.8).
6. 10 times: put the holders where the cubic path says (13.7); one Newton substep of 0.001 s.
7. Read f^(k+1) at both end joints (13.9): λ + damping.
8. Write it: on the load (`L.f_cable`), on the carrier (`f_ext`).
9. **Correct the velocities** of load and carriers with (f^(k+1) − f^k)/2 (13.10); overwrite the velocity histories and
   the velocities used as the start of the next cubic path.
10. Collision check on the new state. Back to 1.

Lines 4–7 are one recorded CUDA graph in the prototype.

### 13.7 The cubic path (details and derivation: §12d point 3b)
- We know position and velocity of an end at k and k+1; Newton needs the 9 points in between. The cubic is the simplest
  curve that respects both positions and both velocities.
- *What happens otherwise* (exp 4B, 100 N cable, correct answer: no change): jump at once → the holder covers 10 ms of
  travel in 1 ms: 32 N rms error. Straight line → the speed is constant in the step and jumps between steps:
  0.24 N. Cubic → 0.05 N.
- *Small imperfection:* v_(k+1) in the path is the one BEFORE the correction of line 9; the next path starts from the
  corrected one. The jump is the size of the correction itself (mm/s) → ≈ 0.01 N by the 5.8 N per m/s rule (mine).

### 13.8 The moving origin (procedure: §12d point 4)
- *Picture:* Newton looks at the cable through a window. The cable flies away; we slide the window along so the cable
  stays in its centre, where float32 is finest. The cable does not notice.
- *The trap:* VBD gets velocities from (position now − previous position)/h, so both must be shifted by the same amount.
  Shifting one would look like 0.125 m in 1 ms = 125 m/s.
- *Evidence* (exp 5, 1 km flight): fixed origin 0.14 → 1.44 N error, growing; sliding origin 0.024 → 0.027 N.
- *What it does not fix:* a and c themselves are float32 WORLD positions (0.06 mm steps at 1000 m). Probably the source of
  the remaining 0.03 N, and of the larger noise of the damping term (0.1–0.16 N, 13.11). Not checked. If it ever matters:
  simulate closer to the world origin, or keep world positions relative to a per-environment origin.

### 13.9 Reading the force
- Newton stores λ per joint in the axes of the joint's PARENT segment. To world: rotate by
  q_parent · q(joint_X_p) (the parent's orientation times the joint frame's orientation in the parent).
- *Sign.* λ points from parent to child, i.e. up along the cable in both end joints:
  - load joint: parent = load holder, child = first segment. The cable pulls the load toward the cable: **f_load = +λ**;
  - carrier joint: parent = last free segment, child = carrier holder. The carrier is pulled back toward the cable:
    **f_carrier = −λ**.
- *Clamp (2026-12-13):* if the total force (λ + damping) points against the cable direction, the cable would be pushing: it is
  set to zero (`pull_only`), on the load and on the carrier.
- *Why λ at the joint is the force on the body:* the holder has no dynamics; whatever the joint pulls on it is passed to
  the body holding it.
- *Why the two ends differ:* the carrier end also carries the cable's weight: 25.6 vs 24.5 N at rest.

### 13.10 Why the bounce grew, and the velocity correction (details: §12d point 6)
- *One sentence:* a force that is always 0.01 s old pushes a little too much on the way up and brakes a little too little
  on the way down; both add energy.
- *How fast:* the size grows by ≈ ω²Δt²/4 per step, i.e. at the rate ω²Δt/4 = 0.314 /s for ω = 11.2 rad/s. Measured:
  0.294 /s growth + 0.004 /s of solver damping that works against it. This agreement is the proof that the cause is
  understood, not just cured.
- *The fix:* after Newton gives f^(k+1), replace "f^k for the whole step" by "the average of f^k and f^(k+1)" in the
  velocity: v += (Δt/2)(f^(k+1) − f^k)/m. Same for the load's rotation with the torques. Carriers: velocity only.
- *Why only the cable force:* RK4 already re-evaluates aero during the step; gravity is constant; thrust is an input held
  over the step. The cable force is the only state-dependent force that is frozen.
- *Why it is legitimate and not a trick:* it is the standard explicit scheme of structural dynamics (Newmark β = 0, γ = ½;
  Sandia manual eq. 12.3.1), whose determinant is exactly 1: it neither adds nor removes energy on average.
- *Its limit:* ωΔt < 2, i.e. at least ≈ 3 steps per bounce. Ours: 0.11 (bounce), 0.12 (carriers free), 0.19 (rocking).
  Check this number again whenever the cable, the load or Δt changes: ω ∝ √(E d²/(L m)).

### 13.11 Damping (details and source: §12d point 7)
- *What it is physically:* a stretched rope gives back a little less energy than it took (internal friction between
  fibres, the material itself). In the model: a damper next to the spring, force = c × stretching speed.
- *Where the number comes from, step by step:*
  1. measured (nylon 6 mooring rope, period 3 s): EA ≈ 1250 kN, B ≈ 6.5 kN·s/m, length ≈ 5 m;
  2. stiffness of their sample: EA/ℓ ≈ 250 kN/m;
  3. loss factor η = ωB/(EA/ℓ) = 2.09 × 6.5/250 ≈ 0.055 (energy lost per cycle / (2π × peak stored energy));
  4. damping ratio ζ = η/2 ≈ 2.8 %;
  5. a damper c = τk gives η = ωτ → at our bounce, ω = 12.4 rad/s: τ ≈ 0.0045 s.
- *What it gives:* a 4 cm bounce falls by half every ≈ 2.4 s. Motions that do not stretch the cable (the 11 s sideways
  swing) are hardly damped: 0.87 → 0.85 m in 40 s.
- *Why we add it ourselves:* Newton computes its damping force inside the solver but does not include it in λ, so the
  load would never feel it (decay 0.011 instead of 0.29 /s), and switching it on shifts the tension (sag 0.76 instead of
  0.57 N). In our readout: f = λ + c_joint (v_child anchor − v_parent anchor).
- *What this leaves out:* the waves inside the cable are only damped by the solver's own numerical damping, and the damping
  force is not applied to the cable's own segments (the cable is 1 % of the load's mass; effect not tested).

### 13.12 Start-up (details: §12d point 1)
- Only carriers and load have initial conditions chosen by the user. The 30 segments also need positions and velocities.
- Positions: straight line, evenly stretched, then 3 s with the ends held so gravity and tension settle.
- Velocities: linear from the load end to the carrier end. Without this, a carrier at 25 m/s yanks a cable at rest.
- Limits today: `build_cables` refuses a cable that starts slack (assert); it needs a catenary start (as in exp 2).

### 13.13 Everything learned, as a table
| # | symptom | cause | fix | evidence |
|---|---|---|---|---|
| 1 | heavy load frozen, forces nonsense | body far from the origin: moves smaller than float32 steps | load in our own kernel; local origin | exp 1b, §4.1 |
| 2 | tension −26 … −35 % | soft ball joints at the ends | prescribe whole segments (holders) | exp 1f, 1g |
| 3 | tension wrong by up to ×12 in sag, shape right | very stiff cable × float32 | nylon-like cable, 1 m segments | exp 2, 2b, 3a–c |
| 4 | tension 11 % too high (10 seg) | per-joint stiffness n·EA/L | (number of joints)·EA/L | exp 1g |
| 5 | NaN with ≥ 10 thin segments | zero inertia about the cable's axis | floor 1e-6 | exp 2 |
| 6 | NaN / spikes when the ends move | jumps in position or speed | cubic path | exp 1e, 4B |
| 7 | error grows with distance flown | fixed origin | re-centre every step, both position arrays | exp 5 |
| 8 | bounce doubles every ≈ 2.3 s | cable force frozen over the step | velocity correction | exp 6 |
| 9 | damping switched on, load not damped | Newton's damping is not in λ | add c × stretching speed in the readout | exp 6, 7 |
| 10 | tension shifted with Newton's damping | probably float32 again (not proven) | Newton's damping off | exp 7 |
| 11 | CUDA graph ignores changes | argument values are frozen at capture | everything that changes goes in GPU arrays | exp 1e |
| 12 | carriers pulled together, crash at ≈ 5 s | leaning cables, no control | vertical cables for tests; control later | §12e 1 |
| 13 | carriers bob, growing slowly | aircraft pitch + cable spring (physics of our model) | none yet | §12e 2 |
| 14 | cable pushes (−12 N) | chain of sticks folds with a delay | end force clamped to pull only | §12e 3 |

General lessons: (a) test each piece against a case with a hand answer before connecting it; (b) more solver iterations
or substeps did not fix precision problems; (c) a growing oscillation is a property of the time scheme, predictable on
paper with one mass and one spring; (d) read in the solver's code what an output contains (λ) before using it.

### 13.14 What is verified, what is not
**Verified (hand calculation or exact solution; numbers in exp 6 unless noted):**
| check | result | expected |
|---|---|---|
| tension at rest, load / carrier end | 24.52 / 25.61 N | 24.5 / 25.6 N |
| bounce period, carriers fixed / free | 0.564 / 0.508 s | 0.560 / 0.506 s |
| load rocking period | 0.329 s | 0.324 s |
| sideways swing period | 10.96 s | ≈ 11.0 s (simple pendulum) |
| growth rate without the correction | 0.294 /s | 0.314 − 0.004 /s |
| decay rate with damping | 0.290 /s | 0.283 + 0.004 /s |
| cone 60°, vertical sum of the forces | 98.0 N | 98.1 N |
| sagging cable (exp 3a, 5, 7) | 0.571 N | 0.570 N |

**Not verified or not tested:**
- (the final code `sim/cables.py` gives the same numbers: `experiments/cable_test.py`, 2026-12-12);
- carriers with aero: only one short run without control so far (§12, test G), no reference to compare with;
- after a crash the frozen environment's cables keep running with meaningless forces (harmless; not plotted);
- slack → taut snap, the hardest case: the cable goes from 0 to full stiffness within a step;
- cable drag, collisions, a breaking-tension flag: not modelled yet;
- why Newton's damping shifts the tension; where the last 0.03 N of noise comes from;
- anything against a real cable (validation).

**Finding on the way (concerns ALL our positions, not the cable): float32 drift far from the origin.** At z ≈ 1000 m a
float32 position moves in steps of 0.06 mm, so adding v·Δt = 60 mm per step rounds the same way for many steps: flying
at v_z = 6 m/s for 20 s ends 117 mm off the ideal path (reproduced with plain float32 additions, no simulator). The load
and the carriers drift together (load relative to carriers: 3 mm in the same run), so the cable does not feel it. Not a
problem now; a per-environment origin would remove it.

### 13.15 Approximations and open items
0. **New (2026-12-13): §12e**: carriers bob on their cables (aircraft pitch + cable spring, not numerical); a cable end force
   that would push is set to zero.
1. **E = 3 GPa: PARKED (user, 2026-12-12).** Bulk nylon; a measured nylon mooring rope is 0.8–0.9 GPa at low load, up to
   ≈ 3.1 GPa at high load (§12d point 7). Real ropes are also nonlinear. A softer cable → lower ω, safer ωΔt.
2. τ is a ballpark (other rope, lower frequency, one matched frequency).
3. Cable attached at the carrier's CoM: PARKED (`PROJECT_PLAN.md` §8.0 item 2f).
4. The holders are massless for us: their 0.1 m is not part of the cable's weight.
5. Cable force constant in DIRECTION and size during our RK4 step; the correction fixes the velocity, not the position
   (error ≈ Δt²Δf/(6m), ≈ 0.006 mm).
6. Diameter 2 mm not yet sized to the load (§6.8).

### 13.16 How to rerun it all (from `codes/`)
| script | shows |
|---|---|
| `experiments/load_test.py` | the load alone: free fall, rest, rocking |
| `experiments/cable_exp3c_nylon_90m.py` | nylon cable accuracy, sag and taut, 30 and 90 m |
| `experiments/cable_exp4_holders.py` | holder direction; jump / line / cubic |
| `experiments/cable_exp5_moving_origin.py` | fixed vs moving origin over 1 km |
| `experiments/cable_exp6_coupling.py` | **the whole loop**: rest, bounce, free carriers, rocking, swing, cone; with and without correction and damping |
| `experiments/cable_exp7_damping_readout.py` | where to apply the damping |

Command: `../.venv/bin/python experiments/<script>`. Best starting point for the dissection: exp 6, case 2, changing one
switch at a time (`correct`, `tau`, `damp_in`).

### 13.17 Questions to test your own understanding
1. Why does each joint need 31 times the stiffness of the cable? (13.3)
2. Why is the shape right while the tension can be wrong? (13.4, §4.2 point 8)
3. What would happen if only `body_q` were shifted? (13.8)
4. Why is the force on the carrier −λ but on the load +λ? (13.9)
5. Without the correction, would a smaller Δt remove the growth? (No: the rate ω²Δt/4 gets smaller but stays positive.)
6. Would a Dyneema cable still be stable with the correction? (13.10: ωΔt ≈ 1.2 < 2, but with little margin, and its force
   precision is the bigger problem.)
7. Why does the sideways swing not die out with cable damping? (13.11)
8. Why must the velocity correction not include aero? (13.10)
