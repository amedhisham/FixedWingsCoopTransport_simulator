# Newton cable experiment 4: how to hold and move the two cable ends (coupling loop, CABLE_SIMULATION_NOTES §12c).
# Nylon-like tether, 30 free segments of 1 m between two kinematic end segments ("holders"), bend stiffness 0.
# A: does the holder's direction matter? Catenary (span 20 m) with the holders pointing in different directions.
# B: how to move the ends over the 10 substeps? Vertical cable stretched to ~100 N, both ends moved up and down
#    together, z = A (1 - cos w t), peak acceleration A w^2. The cable's length does not change, so the tension must
#    stay ~constant (only the cable's own 0.1 kg is accelerated); anything more is numerical.
# Run from codes/:  ../.venv/bin/python experiments/cable_exp4_holders.py
import numpy as np, warp as wp, newton
wp.config.quiet = True

L, S, n_free = 30.0, 20.0, 30
d, rho_c, E, g = 0.002, 1140.0, 3e9, 9.81
EA = E * np.pi * (d / 2) ** 2
dt, substeps, iters = 0.01, 10, 20
l_seg = L / n_free
k_joint = (n_free + 1) * EA / L                    # n_free + 1 joints in series stretch like the whole cable


@wp.kernel
def move_holders(body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector),
                 idx: wp.array(dtype=int), centre: wp.array(dtype=wp.vec3), quat: wp.array(dtype=wp.quat),
                 z0: wp.array(dtype=float), v0: wp.array(dtype=float), z1: wp.array(dtype=float),
                 v1: wp.array(dtype=float), s: float, h: float, mode: int):
    # displacement z between step k (z0, v0) and k+1 (z1, v1) at fraction s of the step
    i = wp.tid()
    z = z1[0]                                                            # mode 0: all at once
    v = v1[0]
    if mode == 1:                                                        # mode 1: straight line
        z = z0[0] + s * (z1[0] - z0[0])
        v = (z1[0] - z0[0]) / h
    if mode == 2:                                                        # mode 2: cubic matching z and v at both ends
        s2 = s * s
        s3 = s2 * s
        z = (2.0*s3 - 3.0*s2 + 1.0) * z0[0] + (s3 - 2.0*s2 + s) * h * v0[0] \
            + (-2.0*s3 + 3.0*s2) * z1[0] + (s3 - s2) * h * v1[0]
        v = ((6.0*s2 - 6.0*s) * (z0[0] - z1[0])) / h + (3.0*s2 - 4.0*s + 1.0) * v0[0] + (3.0*s2 - 2.0*s) * v1[0]
    body_q[idx[i]] = wp.transform(centre[i] + wp.vec3(0.0, 0.0, z), quat[i])
    body_qd[idx[i]] = wp.spatial_vector(wp.vec3(0.0, 0.0, v), wp.vec3(0.0, 0.0, 0.0))


def build(pts, dir_a, dir_b, l_hold):
    """Free cable through pts; holder A ends at pts[0] coming from direction dir_a, holder B starts at pts[-1]."""
    points = [wp.vec3(*p) for p in [pts[0] + l_hold * np.array(dir_a), *pts, pts[-1] + l_hold * np.array(dir_b)]]
    b = newton.ModelBuilder()
    cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
    segs, joints = b.add_rod(rod=newton.Rod(points, radius=d / 2), cfg=cfg, stretch_stiffness=k_joint,
                             stretch_damping=0.0, bend_stiffness=0.0, bend_damping=0.0)
    for sb in (segs[0], segs[-1]):
        b.body_mass[sb] = 0.0; b.body_inv_mass[sb] = 0.0
        b.body_inertia[sb] = wp.mat33(0.0); b.body_inv_inertia[sb] = wp.mat33(0.0)
    for sb in segs[1:-1]:
        I = np.array(b.body_inertia[sb]).reshape(3, 3); I[2, 2] = max(I[2, 2], 1e-6)
        b.body_inertia[sb] = wp.mat33(*I.flatten()); b.body_inv_inertia[sb] = wp.mat33(*np.linalg.inv(I).flatten())
    b.color()
    return b, segs, joints


def run(b, segs, joints, n_steps, z_of_t=None, mode=0, gap_b=0.0):
    if gap_b:                                                            # stretch: move holder B by gap_b along -z
        q = b.body_q[segs[-1]]
        b.body_q[segs[-1]] = wp.transform(wp.vec3(q.p[0], q.p[1], q.p[2] - gap_b), q.q)
    model = b.finalize()
    solver = newton.solvers.SolverVBD(model, iterations=iters)
    s = [model.state(), model.state()]
    ctl = model.control()
    hold = [segs[0], segs[-1]]
    q0 = s[0].body_q.numpy()[hold]
    idx = wp.array(hold, dtype=int); centre = wp.array(q0[:, :3], dtype=wp.vec3); quat = wp.array(q0[:, 3:], dtype=wp.quat)
    z0, v0, z1, v1 = (wp.zeros(1, dtype=float) for _ in range(4))

    def one_step():
        for i in range(substeps):
            if z_of_t:
                wp.launch(move_holders, dim=2, inputs=[s[i % 2].body_q, s[i % 2].body_qd, idx, centre, quat,
                                                       z0, v0, z1, v1, (i + 1) / substeps, dt, mode])
            s[i % 2].clear_forces()
            solver.step(s[i % 2], s[(i + 1) % 2], ctl, None, dt / substeps)

    one_step()
    with wp.ScopedCapture() as cap:
        one_step()
    lam = []
    for k in range(n_steps):
        if z_of_t:
            (za, va), (zb, vb) = z_of_t(k * dt), z_of_t((k + 1) * dt)
            z0.fill_(za); v0.fill_(va); z1.fill_(zb); v1.fill_(vb)
        wp.capture_launch(cap.graph)
        lv = solver.joint_lambda_lin.numpy()
        lam.append([np.linalg.norm(lv[joints[0]]), np.linalg.norm(lv[joints[-1]])])
    return np.array(lam), s[0].body_q.numpy()[segs[1:-1], :3]


# ---- A: catenary, holder direction -------------------------------------------------------------------------------
lo, hi = 0.5, 1e3
for _ in range(200):
    a = 0.5 * (lo + hi)
    lo, hi = (a, hi) if 2 * a * np.sinh(S / (2 * a)) > L else (lo, a)
arc = np.linspace(-L / 2, L / 2, n_free + 1)
z_c = np.sqrt(a * a + arc * arc)
pts = np.stack([a * np.arcsinh(arc / a), 0 * arc, z_c - z_c.mean()], axis=1)
mid = 0.5 * (pts[1:] + pts[:-1])
T_ex = rho_c * np.pi * (d / 2) ** 2 * g * np.sqrt(a * a + (L / 2) ** 2)
print(f"A: catenary, exact end tension {T_ex:.3f} N")
for name, da, db, lh in (("horizontal, outward", (-1, 0, 0), (1, 0, 0), 1.0), ("vertical, up", (0, 0, 1), (0, 0, 1), 1.0),
                         ("sideways", (0, 1, 0), (0, 1, 0), 1.0), ("one up, one sideways", (0, 0, 1), (0, 1, 0), 1.0),
                         ("vertical, up, 0.1 m long", (0, 0, 1), (0, 0, 1), 0.1)):
    lam, c = run(*build(pts, da, db, lh), 800)
    T = lam[-100:].mean(axis=0)
    print(f"  holders {name:<26} T = {T[0]:.3f} / {T[1]:.3f} N ({100 * (T.mean() / T_ex - 1):+.1f} %), "
          f"max shape error {100 * np.linalg.norm(c - mid, axis=1).max():.1f} cm")

# ---- B: ends moving together, path over the substeps ----------------------------------------------------------------
A_osc, w = 3.5, 2.0
print(f"\nB: stretched cable, both ends moving together, peak acceleration {A_osc * w * w:.0f} m/s^2, "
      f"peak speed {A_osc * w:.0f} m/s")
pts = np.stack([0 * arc, 0 * arc, np.linspace(L / 2, -L / 2, n_free + 1)], axis=1)
T_settle, T_move = 5.0, 6.0
m_free = rho_c * np.pi * (d / 2) ** 2 * L
def z_of_t(t):
    tau = max(t - T_settle, 0.0)
    return A_osc * (1 - np.cos(w * tau)), A_osc * w * np.sin(w * tau)
for mode, name in ((0, "all at once (first substep)"), (1, "straight line"), (2, "cubic (positions + velocities)")):
    lam, _ = run(*build(pts, (0, 0, 1), (0, 0, -1), 1.0), int((T_settle + T_move) / dt), z_of_t, mode, gap_b=100.0 * L / EA)
    n0 = int(T_settle / dt)
    t = dt * np.arange(1, len(lam) + 1)[n0:]
    acc = A_osc * w * w * np.cos(w * (t - T_settle))
    # exact: mean tension fixed by the stretch; top/bottom = mean +- m_free (g + a) / 2
    T_mean = lam[n0 - 100:n0].mean()
    ex = np.stack([T_mean + m_free * (g + acc) / 2, T_mean - m_free * (g + acc) / 2], axis=1)
    err = lam[n0:] - ex
    print(f"  {name:<32} static mean {T_mean:.2f} N, error while moving: rms {np.sqrt((err**2).mean()):6.2f} N, "
          f"max {np.abs(err).max():6.2f} N")
