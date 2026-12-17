import numpy as np
from scipy.optimize import elementwise

# Inverse flight dynamics (Franchi & Gabellieri, Sec. III): desired path + cable force -> thrust and surfaces.
# Plain NumPy, outside the simulator. Vectors are time series in the world frame: one row per time sample, (K, 3).


# Steps 0-3: path -> required force, and the trajectory frame: e_a forward, s left, n up (where the lift must point).
def trajectory_frame(v, a, f_ext, m, g):
    e_a = v / np.linalg.norm(v, axis=1, keepdims=True)         # flight direction, no wind (eq. 4)
    up = np.array([0.0, 0.0, 1.0])
    F_req = m * a + m * g * up - f_ext                         # what thrust + aero must give (eq. 14)
    f_par = np.sum(F_req * e_a, axis=1)                        # its part along the flight direction (eq. 15)
    F_perp = F_req - f_par[:, None] * e_a                      # its part across it
    f_perp = np.linalg.norm(F_perp, axis=1)
    # f_perp ~ 0: lift direction undefined -> wings level: "up", made perpendicular to e_a (paper Sec. III-B)
    up_perp = up - (e_a @ up)[:, None] * e_a
    n_level = up_perp / np.linalg.norm(up_perp, axis=1, keepdims=True)
    small = f_perp < 1e-6
    n = np.where(small[:, None], n_level, F_perp / np.maximum(f_perp, 1e-12)[:, None])   # eq. 16
    s = np.cross(n, e_a)                                       # = body y-axis: no sideslip (eqs. 16, 17)
    return e_a, s, n, f_par, f_perp

# Step 6 with eq. 29: alpha and thrust T. Lift and drag curves C_L(alpha), C_D(alpha) are passed in (step 5: the
# surfaces do not change them). Root search in [alpha_lo, alpha_hi] (the range where the lift curve is valid), for all
# samples at once; it needs opposite signs at the two ends: if not, alpha = T = NaN (not flyable at that sample).
def solve_alpha_thrust(f_par, f_perp, qS, C_L, C_D, alpha_lo, alpha_hi):
    # f_par, f_perp, qS passed as args, not read from outside: find_root keeps evaluating only the samples that have
    # not converged yet, and shrinks args to match
    def residual(al, f_par, f_perp, qS):                               # eq. 29, zero at the solution
        return (f_perp - qS * C_L(al)) * np.cos(al) - (f_par + qS * C_D(al)) * np.sin(al)

    lo = np.full_like(f_perp, alpha_lo)
    hi = np.full_like(f_perp, alpha_hi)
    alpha = elementwise.find_root(residual, (lo, hi), args=(f_par, f_perp, qS)).x
    T = (f_par + qS * C_D(alpha)) / np.cos(alpha)                     # from the "along" line of eq. 21
    return alpha, T


# Step 4: the body axes, rotating the trajectory frame about s by alpha (eqs. 18, 19). R: (K, 3, 3), columns c, s, n_b.
def attitude(e_a, s, n, alpha):
    ca, sa = np.cos(alpha)[:, None], np.sin(alpha)[:, None]
    c = ca * e_a + sa * n                                              # nose
    n_b = -sa * e_a + ca * n                                           # body up
    return np.stack([c, s, n_b], axis=2)

# Steps 7-8 (first half): body rotation rate omega^B and its rate omega_dot^B from the attitude samples R (eq. 24),
# with numerical time derivatives (np.gradient: central differences; edge_order=2: accurate at the two ends too).
def body_rates(R, dt):
    R_dot = np.gradient(R, dt, axis=0, edge_order=2)               # derivative of each axis c, s, n_b
    c, s, n = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    c_dot, s_dot, n_dot = R_dot[:, :, 0], R_dot[:, :, 1], R_dot[:, :, 2]
    omega_W = 0.5 * (np.cross(c, c_dot) + np.cross(s, s_dot) + np.cross(n, n_dot))   # eq. 24
    omega_B = np.einsum("kji,kj->ki", R, omega_W)                  # R^T omega^W, for every sample
    omega_dot_B = np.gradient(omega_B, dt, axis=0, edge_order=2)
    return omega_B, omega_dot_B

# Step 8: the moment that produces this rotation, Euler's equation backwards (eq. 25). tau_ext = 0 (cable at the CoM),
# tau_prop = 0 (not modelled). FLU body frame, like the simulator.
def required_moment(omega_B, omega_dot_B, I_B):
    I_omega = omega_B @ I_B.T                                          # I_B omega for every sample (I_B is symmetric)
    return omega_dot_B @ I_B.T + np.cross(omega_B, I_omega)


# Step 9: the surfaces u = (d_a, d_e, d_r) that give this moment (eqs. 26-28), with the simulator's moment model
# (B&M, FRD sandwich, sim/rotational.py aero_torque), beta = 0. c: the airframe dict (AEROSONDE_FRD).
def surfaces(tau_req_B, alpha, V_a, omega_B, c, rho):
    qS = 0.5 * rho * V_a**2 * c["S"]
    # FLU -> FRD (T = diag(1, -1, -1)) for the book's formulas; u at the end has no frame
    flu_to_frd = np.array([1.0, -1.0, -1.0])
    tau = tau_req_B * flu_to_frd
    p, q, r = (omega_B * flu_to_frd).T
    # required coefficients (eq. 26, without D_omega)
    C_req = np.stack([tau[:, 0] / (qS * c["b"]), tau[:, 1] / (qS * c["c_bar"]), tau[:, 2] / (qS * c["b"])], axis=1)
    # passive part: everything except the surfaces (beta = 0)
    kb, kc = c["b"] / (2.0 * V_a), c["c_bar"] / (2.0 * V_a)
    C_passive = np.stack([c["Cl0"] + c["Cl_p"] * kb * p + c["Cl_r"] * kb * r,
                          c["Cm0"] + c["Cm_alpha"] * alpha + c["Cm_q"] * kc * q,
                          c["Cn0"] + c["Cn_p"] * kb * p + c["Cn_r"] * kb * r], axis=1)
    # what each surface does to each axis (eq. 27): rows l, m, n; columns d_a, d_e, d_r
    B_eff = np.array([[c["Cl_da"], 0.0, c["Cl_dr"]],
                      [0.0, c["Cm_de"], 0.0],
                      [c["Cn_da"], 0.0, c["Cn_dr"]]])
    return np.linalg.solve(B_eff, (C_req - C_passive).T).T            # eq. 28, all samples at once


# Feasibility flags per sample and per reason (paper Sec. III-B "Feasibility"), a printed summary and a .txt report.
# delta_max: (d_a, d_e, d_r) limits [rad]. T_max, delta_max are dummies for now (SIM_MODEL_NOTES.md C.4c).
def feasibility(t, alpha, T, u, T_max, delta_max, report_path=None):
    flags = {
        "no_alpha": np.isnan(alpha),                              # no alpha in range: too slow, too tight, push-over
        "T_negative": T < 0.0,                                    # brake harder than drag can
        "T_too_high": T > T_max,
        "surface_limit": np.any(np.abs(u) > delta_max, axis=1),   # some deflection beyond its limit
    }
    bad = np.any(np.stack(list(flags.values())), axis=0)

    header = f"inverse map: not flyable at {bad.sum()} of {len(t)} samples"
    counts = [f"  {name:14s} {f.sum():6d} samples" for name, f in flags.items()]
    print("\n".join([header] + counts))                               # summary on screen
    if report_path is not None:                                       # + the time intervals in the report
        when = [f", {intervals(t, f)}" if f.any() else "" for f in flags.values()]
        with open(report_path, "w") as file:
            file.write("\n".join([header] + [c + w for c, w in zip(counts, when)]) + "\n")
    return flags


# Time intervals where a flag is on, as text: "t = 1.20-1.48 s, 3.02-3.10 s"
def intervals(t, f):
    edges = np.diff(np.concatenate([[0], f.astype(int), [0]]))   # +1 where a run starts, -1 after it ends
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0] - 1
    return "t = " + ", ".join(f"{t[a]:.2f}-{t[b]:.2f} s" for a, b in zip(starts, ends))


# The whole map (Sec. III, steps 0-9) for one aircraft. t: (K,) evenly spaced times; v, a, f_ext: (K, 3) world, FLU.
# c: airframe dict (AEROSONDE_FRD); C_L, C_D: lift and drag curves of alpha; [alpha_lo, alpha_hi]: where to look for alpha.
# Returns a dict of time series, plus the feasibility flags (printed summary, optional .txt report).
def inverse_map(t, v, a, f_ext, c, rho, g, I_B, C_L, C_D, alpha_lo, alpha_hi, report_path=None):
    dt = t[1] - t[0]
    V_a = np.linalg.norm(v, axis=1)                                   # airspeed (no wind)
    qS = 0.5 * rho * V_a**2 * c["S"]

    e_a, s, n, f_par, f_perp = trajectory_frame(v, a, f_ext, c["m"], g)                     # steps 0-3
    alpha, T = solve_alpha_thrust(f_par, f_perp, qS, C_L, C_D, alpha_lo, alpha_hi)          # steps 5-6
    R = attitude(e_a, s, n, alpha)                                                          # step 4
    omega_B, omega_dot_B = body_rates(R, dt)                                                # step 7
    tau_B = required_moment(omega_B, omega_dot_B, I_B)                                      # step 8
    u = surfaces(tau_B, alpha, V_a, omega_B, c, rho)                                        # step 9

    delta_max = np.array([c["da_max"], c["de_max"], c["dr_max"]])
    flags = feasibility(t, alpha, T, u, c["T_max"], delta_max, report_path)
    return {"T": T, "u": u, "alpha": alpha, "R": R, "omega_B": omega_B, "omega_dot_B": omega_dot_B,
            "tau_B": tau_B, "flags": flags}


# Map output -> commands the simulator can take: where the map found no alpha (NaN), hold the last valid command
# (as an autopilot keeps its last setting); then clip T and the surfaces to their limits. Prints what was changed.
def make_flyable(T, u, T_min, T_max, delta_max):
    T, u = T.copy(), u.copy()
    nan = np.isnan(T) | np.any(np.isnan(u), axis=1)
    if nan.all():
        raise ValueError("inverse map: no flyable sample at all, nothing to hold")
    last = np.maximum.accumulate(np.where(nan, 0, np.arange(len(T))))   # index of the last valid sample so far
    first = np.argmax(~nan)
    last[:first] = first                                                 # NaN at the start: use the first valid one
    T, u = T[last], u[last]
    clipped = (T < T_min) | (T > T_max) | np.any(np.abs(u) > delta_max, axis=1)
    T = np.clip(T, T_min, T_max)
    u = np.clip(u, -delta_max, delta_max)
    print(f"make_flyable: {nan.sum()} samples held at the last valid command, {clipped.sum()} clipped to the limits")
    return T, u