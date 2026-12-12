# Newton cable experiment 2: sagging cable vs the exact catenary.
# Free cable of length L between two kinematic end segments (fix 1) at the same height, span S < L, initialised
# exactly on the catenary. Exact: z(x) = a cosh(x/a) (up to a constant), L = 2 a sinh(S / 2a), horizontal tension
# H = mu g a, end tension T_end = mu g sqrt(a^2 + (L/2)^2). If the solver is right the cable stays on the catenary
# and reports T_end. Origin at the middle of the sag. Run from codes/:
#   ../.venv/bin/python experiments/cable_exp2_catenary.py
import numpy as np, warp as wp, newton
wp.config.quiet = True

L, S, d, rho_c, E, g = 30.0, 20.0, 0.003, 970.0, 100e9, 9.81
EA = E * np.pi * (d / 2) ** 2
dt, substeps, iters, T_end, T_avg = 0.01, 10, 20, 8.0, 1.0

def bisect(f, lo, hi, n=200):                                         # f(lo) and f(hi) of opposite sign
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(lo) * f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


a = bisect(lambda a: 2 * a * np.sinh(S / (2 * a)) - L, 0.5, 1e3)      # catenary parameter
sag_exact = a * (np.cosh(S / (2 * a)) - 1.0)
z_shift = sag_exact / 2                                               # puts the origin at the middle of the sag


def catenary_point(s):
    """Point at arc length s from the lowest point (negative = left), ends at height 0 before the shift."""
    x = a * np.arcsinh(s / a)
    z = np.sqrt(a * a + s * s) - a * np.cosh(S / (2 * a))
    return np.array([x, 0.0, z + z_shift])


def make_kinematic(b, body):
    b.body_mass[body] = 0.0
    b.body_inv_mass[body] = 0.0
    b.body_inertia[body] = wp.mat33(0.0)
    b.body_inv_inertia[body] = wp.mat33(0.0)


def run(n_free, E_scale=1.0, offset=0.0):
    l_seg = L / n_free
    n_seg = n_free + 2                                                # + one kinematic end segment each side
    EAr = EA * E_scale
    off = np.array([0.0, 0.0, offset])
    pts = [off + catenary_point(-L / 2 + i * l_seg) for i in range(n_free + 1)]
    left = pts[0] + np.array([-l_seg, 0, 0]); right = pts[-1] + np.array([l_seg, 0, 0])   # horizontal end segments
    points = [wp.vec3(*p) for p in [left, *pts, right]]
    b = newton.ModelBuilder()
    rod = newton.Rod(points, radius=d / 2)
    cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
    k_joint = n_free * EAr / L                                         # n_free joints carry the free length's stretch
    segs, rod_joints = b.add_rod(rod=rod, cfg=cfg, stretch_stiffness=k_joint, stretch_damping=0.0,
                                 bend_stiffness=0.0, bend_damping=0.0)
    mu = b.body_mass[segs[1]] / l_seg                                 # actual mass per metre of the model
    make_kinematic(b, segs[0]); make_kinematic(b, segs[-1])
    for sb in segs[1:-1]:                                             # thin capsule: inertia about its own axis ~0
        I = np.array(b.body_inertia[sb]).reshape(3, 3)                # (twist free) -> singular; set a small floor
        I[2, 2] = max(I[2, 2], 1e-6)
        b.body_inertia[sb] = wp.mat33(*I.flatten())
        b.body_inv_inertia[sb] = wp.mat33(*np.linalg.inv(I).flatten())
    b.color()
    model = b.finalize()

    solver = newton.solvers.SolverVBD(model, iterations=iters)
    s = [model.state(), model.state()]
    ctl = model.control()

    def one_step():
        for i in range(substeps):
            s[i % 2].clear_forces()
            solver.step(s[i % 2], s[(i + 1) % 2], ctl, None, dt / substeps)

    one_step()
    with wp.ScopedCapture() as cap:
        one_step()
    n_steps, n_avg = int(T_end / dt), int(T_avg / dt)
    fl, fr = [], []
    for k in range(n_steps):
        wp.capture_launch(cap.graph)
        if k >= n_steps - n_avg:
            lam = solver.joint_lambda_lin.numpy()
            fl.append(np.linalg.norm(lam[rod_joints[0]])); fr.append(np.linalg.norm(lam[rod_joints[-1]]))
    q = s[0].body_q.numpy()
    # --- A: applied force from the solver's own internals, F_local = k_eff*u + s*lambda per row ---
    rho = solver.joint_rho.numpy(); Km = solver.joint_material_k.numpy(); cst = solver.joint_constraint_start.numpy()
    lam_all = solver.joint_lambda_lin.numpy()
    Xp = model.joint_X_p.numpy(); Xc = model.joint_X_c.numpy(); par = model.joint_parent.numpy(); chi = model.joint_child.numpy()
    def T(x): return wp.transform(wp.vec3(*x[:3]), wp.quat(*x[3:]))
    def coeffs(K, r):
        return (K / (K + r), K * r / (K + r)) if (K > 0 and r > 0) else (0.0, 0.0)
    F_app, KC = [], []
    for j in (rod_joints[0], rod_joints[-1]):
        Xwp = T(q[par[j]]) * T(Xp[j]); Xwc = T(q[chi[j]]) * T(Xc[j])
        Cw = np.array(wp.transform_get_translation(Xwc)) - np.array(wp.transform_get_translation(Xwp))
        u = np.array(wp.quat_rotate_inv(wp.transform_get_rotation(Xwp), wp.vec3(*Cw)))
        c0 = cst[j]
        s_st, k_st = coeffs(Km[c0], rho[c0]); s_sh, k_sh = coeffs(Km[c0 + 1], rho[c0 + 1])
        f = np.array([k_sh * u[0] + s_sh * lam_all[j][0], k_sh * u[1] + s_sh * lam_all[j][1], k_st * u[2] + s_st * lam_all[j][2]])
        F_app.append(np.linalg.norm(f))
        KC.append(np.linalg.norm([Km[c0 + 1] * u[0], Km[c0 + 1] * u[1], Km[c0] * u[2]]))
        RHO = (rho[c0], Km[c0])
    # --- D: statics readout: end pulls along the first/last free segment, magnitudes from Newton's laws ---
    m_free = model.body_mass.numpy()[segs[1:-1]]
    F_total = m_free.sum() * np.array([0.0, 0.0, g])          # static: ends together hold up the weight
    def seg_dir(b):                                           # unit vector of a segment, from its local +z
        return np.array(wp.quat_rotate(wp.quat(*q[b][3:]), wp.vec3(0.0, 0.0, 1.0)))
    tL = -seg_dir(segs[1]); tR = seg_dir(segs[-2])            # pulls point from the free cable towards each end
    M = np.stack([tL, tR], axis=1)
    TLR, *_ = np.linalg.lstsq(M, F_total, rcond=None)
    zc = q[segs[1:-1], 2] - offset                                              # free segment centres
    # exact heights of the free segment centres (midpoint of each segment's chord)
    z_ex = np.array([(catenary_point(-L / 2 + i * l_seg)[2] + catenary_point(-L / 2 + (i + 1) * l_seg)[2]) / 2
                     for i in range(n_free)])
    T_exact = mu * g * np.sqrt(a * a + (L / 2) ** 2)
    return dict(sag=z_shift - zc.min(), sag_ex=z_shift - z_ex.min(), shape_err=np.abs(zc - z_ex).max(),
                TL=np.mean(fl), TR=np.mean(fr), T_ex=T_exact, W=mu * g * L, Fapp=F_app, KC=KC, stat=TLR, rho=RHO)


print(f"catenary: L {L} m, span {S} m, exact end tension computed per run (~1.09 N)\n")
print(f"{'case':<30}{'lambda L/R':>16}{'A: applied F L/R':>20}{'K*C L/R':>16}{'D: statics L/R':>18}{'exact':>8}{'rho/K':>8}")
for name, kw in [("10 seg", dict(n_free=10)), ("30 seg", dict(n_free=30)), ("50 seg", dict(n_free=50)),
                 ("30 seg, E/100 (softer)", dict(n_free=30, E_scale=0.01)), ("50 seg, E/100 (softer)", dict(n_free=50, E_scale=0.01)),
                 ("30 seg, moved +100 m", dict(n_free=30, offset=100.0)), ("10 seg, moved +100 m", dict(n_free=10, offset=100.0))]:
    r = run(**kw)
    print(f"{name:<30}{r['TL']:>8.3f}/{r['TR']:<7.3f}{r['Fapp'][0]:>11.3f}/{r['Fapp'][1]:<8.3f}{r['KC'][0]:>8.3f}/{r['KC'][1]:<7.3f}"
          f"{r['stat'][0]:>10.3f}/{r['stat'][1]:<7.3f}{r['T_ex']:>8.3f}{r['rho'][0] / r['rho'][1]:>8.1f}")
