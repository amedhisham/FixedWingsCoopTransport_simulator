# Newton cable experiment 3a: catenary check with NYLON-like values (CABLE_SIMULATION_NOTES §12a), lambda readout.
# Based on cable_exp2_catenary.py.
# Free cable of length L between two kinematic end segments (fix 1) at the same height, span S < L, initialised
# exactly on the catenary. Exact: z(x) = a cosh(x/a) (up to a constant), L = 2 a sinh(S / 2a), horizontal tension
# H = mu g a, end tension T_end = mu g sqrt(a^2 + (L/2)^2). If the solver is right the cable stays on the catenary
# and reports T_end. Origin at the middle of the sag. Run from codes/:
#   ../.venv/bin/python experiments/cable_exp2_catenary.py
import numpy as np, warp as wp, newton
wp.config.quiet = True

L, S, d, rho_c, E, g = 30.0, 20.0, 0.002, 1140.0, 3e9, 9.81   # nylon-like (E bulk polymer, not a rope value)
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


def run(n_free):
    l_seg = L / n_free
    n_seg = n_free + 2                                                # + one kinematic end segment each side
    pts = [catenary_point(-L / 2 + i * l_seg) for i in range(n_free + 1)]
    left = pts[0] + np.array([-l_seg, 0, 0]); right = pts[-1] + np.array([l_seg, 0, 0])   # horizontal end segments
    points = [wp.vec3(*p) for p in [left, *pts, right]]
    b = newton.ModelBuilder()
    rod = newton.Rod(points, radius=d / 2)
    cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
    k_joint = n_free * EA / L                                         # n_free joints carry the free length's stretch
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
    zc = q[segs[1:-1], 2]                                              # free segment centres
    # exact heights of the free segment centres (midpoint of each segment's chord)
    z_ex = np.array([(catenary_point(-L / 2 + i * l_seg)[2] + catenary_point(-L / 2 + (i + 1) * l_seg)[2]) / 2
                     for i in range(n_free)])
    T_exact = mu * g * np.sqrt(a * a + (L / 2) ** 2)
    return dict(sag=z_shift - zc.min(), sag_ex=z_shift - z_ex.min(), shape_err=np.abs(zc - z_ex).max(),
                TL=np.mean(fl), TR=np.mean(fr), T_ex=T_exact, W=mu * g * L)


print(f"catenary: free length {L} m, span {S} m, a = {a:.3f} m, exact sag {sag_exact:.3f} m "
      f"(sag of the free-segment centres compared below)\n")
print(f"{'free seg':>8}{'sag':>8}{'exact':>8}{'max shape err':>15}{'T left':>9}{'T right':>9}{'T exact':>9}"
      f"{'err %':>8}{'cable weight':>14}")
for n in (10, 20, 30, 50):
    r = run(n)
    err = 100 * ((r['TL'] + r['TR']) / 2 / r['T_ex'] - 1)
    print(f"{n:>8}{r['sag']:>8.3f}{r['sag_ex']:>8.3f}{r['shape_err']:>13.4f} m{r['TL']:>9.3f}{r['TR']:>9.3f}"
          f"{r['T_ex']:>9.3f}{err:>+8.1f}{r['W']:>12.3f} N")
