# Newton cable experiment 1e: read the force on the anchor from Newton's laws instead of the solver's lambda.
# Load near the origin (float32 precision, see exp 1b/1c). Phase 1: static settle. Phase 2: anchor moved up and
# down, z = Z0 + A (1 - cos(w tau)), tau = time since the motion started (starts at rest, no jump);
# quasi-static expectation T_top ~ (m_load + m_cable) (g + a_anchor), a_anchor = A w^2 cos(w tau).
# Run from codes/:  ../.venv/bin/python experiments/cable_exp1e_force.py
import numpy as np, warp as wp, newton
wp.config.quiet = True

L, d, rho_c, E, g = 30.0, 0.003, 970.0, 100e9, 9.81
A_area = np.pi * (d / 2) ** 2
m_load = 10.0
dt, substeps, iters = 0.01, 10, 20
Z0 = L + 0.2                                  # anchor height: the load hangs near z = 0
T_settle, T_move = 10.0, 10.0
A_osc, w_osc = 0.5, 2.0                       # anchor oscillation amplitude [m], frequency [rad/s]


@wp.kernel
def move_anchor(body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector),
                idx: int, t: wp.array(dtype=float), h: float, z0: float, a: float, w: float, on: int):
    # kinematic anchor: we write its pose and velocity (Newton does not move it); t advances by h each substep
    tt = t[0] + h
    t[0] = tt
    z = z0
    vz = float(0.0)
    if on == 1:
        z = z0 + a * (1.0 - wp.cos(w * tt))
        vz = a * w * wp.sin(w * tt)
    body_q[idx] = wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())
    body_qd[idx] = wp.spatial_vector(wp.vec3(0.0, 0.0, vz), wp.vec3(0.0, 0.0, 0.0))


def run(n_seg):
    l_seg = L / n_seg
    b = newton.ModelBuilder()
    anchor = b.add_link(xform=wp.transform((0.0, 0.0, Z0), wp.quat_identity()), is_kinematic=True)
    j_anchor = b.add_joint_free(child=anchor)
    b.add_shape_sphere(anchor, radius=0.1)
    rod = newton.Rod.create_straight(start=wp.vec3(0, 0, Z0), direction=wp.vec3(0, 0, -1), length=L,
                                     segment_count=n_seg, radius=d / 2)
    cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
    segs, rod_joints = b.add_rod(rod=rod, cfg=cfg, stretch_stiffness=E * A_area / l_seg, stretch_damping=0.0,
                                 bend_stiffness=0.0, bend_damping=0.0, wrap_in_articulation=False)
    load_cfg = b.default_shape_cfg.copy(); load_cfg.density = m_load / (4 / 3 * np.pi * 0.2 ** 3)
    load = b.add_link(xform=wp.transform((0.0, 0.0, Z0 - L - 0.2), wp.quat_identity()))
    b.add_shape_sphere(load, radius=0.2, cfg=load_cfg)
    j_top = b.add_joint_ball(parent=anchor, child=segs[0],
                             child_xform=wp.transform(wp.vec3(0, 0, -0.5 * l_seg), wp.quat_identity()))
    j_bot = b.add_joint_ball(parent=segs[-1], child=load,
                             parent_xform=wp.transform(wp.vec3(0, 0, 0.5 * l_seg), wp.quat_identity()),
                             child_xform=wp.transform(wp.vec3(0, 0, 0.2), wp.quat_identity()))
    b.add_articulation(sorted([j_anchor, j_top, *rod_joints, j_bot]))
    b.color()
    model = b.finalize()

    mass = model.body_mass.numpy()
    hanging = np.array([*segs, load])                 # every body below the anchor
    m_hang = mass[hanging]
    m_tot = float(m_hang.sum())

    solver = newton.solvers.SolverVBD(model, iterations=iters)
    s = [model.state(), model.state()]
    ctl = model.control()
    t_dev = wp.zeros(1, dtype=float)
    on = [0]

    def one_step():
        for i in range(substeps):
            wp.launch(move_anchor, dim=1, inputs=[s[i % 2].body_q, s[i % 2].body_qd, anchor, t_dev,
                                                   dt / substeps, Z0, A_osc, w_osc, on[0]])
            s[i % 2].clear_forces()
            solver.step(s[i % 2], s[(i + 1) % 2], ctl, None, dt / substeps)

    on[0] = 0
    one_step()                                        # warm-up step (static), executed for real
    graphs = {}
    for flag in (0, 1):                               # one graph per phase (the flag is frozen in the graph)
        on[0] = flag
        with wp.ScopedCapture() as cap:               # capture records, does not execute
            one_step()
        graphs[flag] = cap.graph

    n1, n2 = int(T_settle / dt), int(T_move / dt)
    t_hist, v_hist, lam_hist = [], [], []
    for k in range(n1 + n2):
        if k == n1:
            t_dev.zero_()                             # tau = 0 when the motion starts
        wp.capture_launch(graphs[0 if k < n1 else 1])
        t_hist.append(float(t_dev.numpy()[0]))
        v_hist.append(s[0].body_qd.numpy()[hanging, :3].copy())          # linear velocities, world frame
        lam_hist.append(solver.joint_lambda_lin.numpy()[j_top].copy())
    t = np.array(t_hist); V = np.array(v_hist); lam = np.array(lam_hist)

    # Newton's laws on everything below the anchor: F_anchor_on_cable = sum m_i (a_i - g_vec)  (vector)
    acc = np.zeros_like(V)
    acc[1:-1] = (V[2:] - V[:-2]) / (2 * dt)                              # central differences
    g_vec = np.array([0.0, 0.0, -g])
    F = np.einsum("i,kij->kj", m_hang, acc - g_vec)
    T_newton = np.linalg.norm(F, axis=1)
    T_lambda = np.linalg.norm(lam, axis=1)
    moving = np.arange(n1 + n2) >= n1
    a_anchor = np.where(moving, A_osc * w_osc ** 2 * np.cos(w_osc * t), 0.0)   # t = tau in the moving phase
    T_qs = m_tot * (g + a_anchor)                                         # quasi-static expectation

    print(f"\n{n_seg} segments, m_total below anchor {m_tot:.3f} kg, static expectation {m_tot * g:.1f} N")
    st = slice(n1 - 200, n1 - 1)                                          # last 2 s of the settle phase
    print(f"  static (last 2 s): lambda {T_lambda[st].mean():6.1f} N   Newton's laws {T_newton[st].mean():6.1f} N")
    mv = slice(n1 + 200, n1 + n2 - 1)                                     # moving phase, after 2 s of transient
    for name, Tm in (("lambda", T_lambda), ("Newton's laws", T_newton)):
        err = Tm[mv] - T_qs[mv]
        print(f"  moving: {name:<14} range {Tm[mv].min():6.1f} … {Tm[mv].max():6.1f} N   "
              f"vs quasi-static {T_qs[mv].min():6.1f} … {T_qs[mv].max():6.1f} N   "
              f"mean |diff| {np.abs(err).mean():5.2f} N, max |diff| {np.abs(err).max():5.2f} N")
    every = 25
    print("  t, quasi-static / lambda / Newton (every 0.25 s, first 2 s of moving after transient):")
    print("   ", "  ".join(f"{T_settle + t[i]:.2f}:{T_qs[i]:.0f}/{T_lambda[i]:.0f}/{T_newton[i]:.0f}"
                          for i in range(n1 + 200, n1 + 400, every)))


for n in (10, 30):
    run(n)
