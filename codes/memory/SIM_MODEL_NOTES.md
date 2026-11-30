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

1. Air data: v_a^W (eq. 4) → v_a^B, e_a^B (eq. 5) → V_a = ‖v_a^B‖ → α (eq. 8), β (eq. 9)   (§1.4)
2. C_passive(α, β, ω^B) — B&M passive moment equations (§1.2.2)
3. B_eff u — B&M control terms (§1.2.1)
4. C = C_passive + B_eff u   (eq. 27)
5. Dynamic pressure: q = ½ ρ V_a²   (eq. 6); regularised q̃ = ½ ρ max(V_a, ε)² when V_a is small
6. Aerodynamic torque, eq. 12 **without the D_ω ω^B term** (§1.3):

   τ_aero^B = q S ( C_ℓ b e₁^B + C_m c̄ e₂^B + C_n b e₃^B )  =  q S ( b C_ℓ , c̄ C_m , b C_n )ᵀ

**Output**

- τ_aero^B ∈ ℝ³ — aerodynamic moment about the CoM, body frame [N·m]
- (intermediate, useful for logging/debugging: C = (C_ℓ, C_m, C_n)ᵀ, α, β, V_a, q)

**Open items touching this module:** FRD→FLU signs; D_ω drop to confirm with professor (§1.3).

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
flip sign; C_ℓ is unchanged. Deflection sign conventions still to be checked against B&M's definitions.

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
  version for R.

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

### 2.3 Modelling assumptions — τ_prop = 0, τ_ext = 0 (for now)

- τ_prop^B: propeller reaction torque (paper eq. 13, τ_prop(u)). Set to 0; model later.
- τ_ext^B: external moment. 0 for a tether attached at the CoM (paper's setup). If attached at r^B off the CoM:
  τ_ext^B = r^B × Rᵀ f_ext^W (paper, after eq. 3). Model later.

### 2.4 Variables

**States (need initial conditions):** ω^B → ω₀, R → R₀ (already listed in §1.4). Both are integrated in this module.

---
---

# Part B: Translational dynamics

## Module 3: thrust and aerodynamics → force, velocity and position

(paper eqs. 7, 10, 11, 13, then eqs. 2 and 1 — run forwards. The inverse-only machinery of Steps 1–6, eqs. 14–23 —
f∥/f⊥ split, trajectory frame, solving for T and α — is **not needed**: T is an input and α is read from the state.)

### 3.1 Overview

**Inputs**

- Control: T — thrust magnitude, T ≥ 0 (saturated to T_max)
- States: p_k^W, v_k^W, R_k   (ω^B not needed: rate terms in the force coefficients are dropped, §3.3)
- Environment: w^W
- External force: f_ext^W = 0   (assumed for now, §3.3; later from the cable)

**Constants inside**

- Lift / drag / side force: C_Lα, C_D0, k, C_Yβ   (§3.2)
- ρ, S   (§1.2.3), ε   (as in Module 1)
- m — mass; g — gravitational acceleration, g^W = −g e₃^W (z-up world, paper Sec. II)   (§3.2)
- Δt — integration time step (same as Module 2)

**Inside, in order**

1. Air data (as §1.4): v_a^B, e_a^B → V_a, α, β, q
2. Aerodynamic directions, eq. 7:

   e_D^B = − e_a^B,   e_L^B = ( n^B − (n^B·e_a^B) e_a^B ) / ‖ n^B − (n^B·e_a^B) e_a^B ‖,   e_Y^B = e_a^B × e_L^B   (7)

   (lift ⟂ airflow, in the plane of airflow and wing normal; at β = 0, e_Y points to the aircraft's right.
   With the regularised ẽ_a, replace e_a by ẽ_a — paper after eq. 7.)

3. Force coefficients (simplified polar, paper Sec. III-C / App. III eqs. 44–46, plus one side-force term):

   C_L = C_Lα α,   C_D = C_D0 + k C_L²,   C_Y = C_Yβ β

4. Aerodynamic force, eq. 10:

   F_aero^B = q S ( C_D e_D^B + C_L e_L^B + C_Y e_Y^B )   (10)

5. Thrust, eq. 13 (tractor propeller):

   F_prop^B = T u_t^B,   u_t^B = c^B = e₁^B   (13)

6. Map to world and add the external force (eq. 11 and the force terms of eq. 2):

   F^W = R ( F_prop^B + F_aero^B ) + f_ext^W

7. Translational dynamics, eq. 2:

   m v̇^W = m g^W + R ( F_prop^B + F_aero^B ) + f_ext^W   (2)

   solved for the acceleration:

   v̇^W = g^W + F^W / m

8. Position kinematics, eq. 1:

   ṗ^W = v^W   (1)

9. Loop: from (p_k, v_k, R_k) → v̇_k (step 7), ṗ_k = v_k (step 8) → integrate → (p_{k+1}, v_{k+1}) → next step.

**Discretisation** — forward (explicit) Euler, same decision as Module 2:

   v_{k+1}^W = v_k^W + Δt · v̇_k^W
   p_{k+1}^W = p_k^W + Δt · v_k^W

**Output**

- v̇_k^W — CoM acceleration (exact, from eq. 2 — not a finite difference; logging/debugging)
- v_{k+1}^W, p_{k+1}^W — velocity and position at the next step (v fed back to Modules 1 and 3)
- (intermediate, for logging/debugging: F^W, C_L, C_D, C_Y, F_aero^B, F_prop^B)

**Open items touching this module:** model fidelity — simplified polar vs B&M's full force model (§3.3);
C_Yβ sign convention (§3.2).

**Implementation check (Warp):** no red flags. Per-aircraft vector algebra (dot, cross, normalise, mat33·vec3) and
two axpy updates. Guard the normalisation in e_L: its denominator vanishes if the airflow is along the wing normal
(α = ±90°) — outside the model's validity anyway, but must not produce NaN. Low-airspeed case handled by the ε
regularisation.

### 3.2 Data to source (4 constants + thrust limit + mass)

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

[ ] sourced from: ______

**Convention note (my derivation — to check):** e_Y = e_a × e_L points to the aircraft's right at β = 0
(forward × up = right), i.e. the same direction as FRD's y-axis — so B&M's C_Yβ may carry over without a sign flip.

### 3.3 Modelling assumptions

- **Control surfaces have negligible effect on lift and drag** — C_L, C_D, C_Y independent of u (same as the paper's
  Step 5). (Paper eq. 10 allows dependence on u in general.)
- **Rate terms dropped from the force coefficients** (e.g. B&M's C_Yp, C_Yr) — small.
- **Linear, pre-stall polar** — valid up to α ≈ 8°–12° (paper App. III). Beyond stall it over-predicts lift.
  Note: the paper's own Sec. V example reports α ≈ 16°, beyond this stated range.
- **f_ext^W = 0** for now — later from the cable.
- [ ] **Discussion to have:** move to B&M's fuller force model (stall blending of C_L, pitch-rate terms C_Lq, C_Dq,
  control terms C_Lδe, C_Dδe, full C_Y)?

> ⚠ **FLAG — these simplifications are a starting point, probably NOT acceptable for the final simulator.**
> In a *controller*, an approximate model can be tolerable because feedback corrects the error (though still
> risky). In the *simulator* the model IS the ground truth — there is no feedback to correct it. With RL this is
> critical: the policy will exploit every model error it can find. Example: the linear C_L = C_Lα α never stalls, so
> lift keeps growing with α — an RL agent would learn to fly at huge α, which is impossible in reality.
> The final simulator needs at least: stall behaviour, control-surface effects on forces, and validity limits
> enforced or flagged.

### 3.4 Variables

- **New control input:** T (thrust magnitude).
- **Aerodynamic directions** e_D, e_L, e_Y — computed every step from the air data and the body axes (eq. 7); no
  initial conditions.
- **States (need initial conditions):** v^W → v₀, R → R₀ (listed in §1.4); **new: p^W — CoM position, world frame → p₀.**
  v and p are integrated in this module; R comes from Module 2.
- Note: p is not used by any force yet (w uniform, f_ext = 0); it will be once the wind is a field w(t, p) or the
  cable is attached.

---
---

# Part C: Parameter data — Aerosonde UAV (sourcing status, 2026-11-30)

Covers the "[ ] sourced from: ______" blanks in §1.2.1, §1.2.2, §1.2.3, §2.2 and §3.2. **Not yet filled in there**:
first the set must be adopted (C.3) and converted FRD → FLU (C.4, issue 5).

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
   [ ] To decide.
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
   stall-blending parameters (M, α0, ε) — exactly what the §3.3 fidelity FLAG asks for later.
5. **FRD → FLU conversion pending** (parked, PROJECT_PLAN §7.1) — must be done before any value goes into §1–§3:
   C_m, C_n rows flip sign (paper footnote 2), I_xz flips sign (§2.2, my derivation), and the signs of β, the rates
   (p, q, r) and the deflections (δ_a, δ_e, δ_r) must be checked against B&M's definitions.
6. **Book table extraction** — see C.1: verify the printed page once.

## C.5 Next step (agreed 2026-11-30)

**Open-loop sanity tests, no tether, basics only:** Modules 1–3 as Warp kernels with parameters from a config,
constant (or simple scheduled) T and u, f_ext = 0, w = 0. E.g. gliding with T = 0, constant-input climb or turn;
check signs, energy, and the analytically checkable pieces (air data, exp map + Taylor branch, renormalisation, free
fall with aerodynamics off). Requires first: C.3 decision, C.4 issue 1 (C_L0) and issue 5 (FRD → FLU); limits
(issue 2) can be placeholders for open-loop tests.
