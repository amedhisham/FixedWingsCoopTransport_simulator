# Newton cable experiment 3b: stretched-cable check with NYLON-like values (CABLE_SIMULATION_NOTES §12a).
# Based on experiment 1g: "fix 1" = no end ball joints. The first and last rod segments themselves are
# kinematic (zero mass and inertia, as in Newton's cantilever example) and we hold them; the cable in between is
# connected to them only through the rod's own joints. Cable stretched by delta between the two ends: exact
# tension known. Origin at the top, middle or bottom. Run from codes/:
#   ../.venv/bin/python experiments/cable_exp1g_kinematic_ends.py
import numpy as np, warp as wp, newton
wp.config.quiet = True

L, d, rho_c, E, g = 30.0, 0.002, 1140.0, 3e9, 9.81   # nylon-like
EA = E * np.pi * (d / 2) ** 2
dt, substeps, iters, T_end, T_avg = 0.01, 10, 20, 8.0, 1.0
T_target = 100.0


def make_kinematic(b, body):
    b.body_mass[body] = 0.0
    b.body_inv_mass[body] = 0.0
    b.body_inertia[body] = wp.mat33(0.0)
    b.body_inv_inertia[body] = wp.mat33(0.0)


def run(n_seg, z_top):
    l_seg = L / n_seg
    k_joint = (n_seg - 1) * EA / L                   # n-1 joints in series must stretch like the whole cable
    k_chain = k_joint / (n_seg - 1)                  # = EA / L
    delta = T_target / k_chain                       # extra separation for ~T_target
    b = newton.ModelBuilder()
    rod = newton.Rod.create_straight(start=wp.vec3(0, 0, z_top), direction=wp.vec3(0, 0, -1), length=L,
                                     segment_count=n_seg, radius=d / 2)
    cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
    segs, rod_joints = b.add_rod(rod=rod, cfg=cfg, stretch_stiffness=k_joint, stretch_damping=0.0,
                                 bend_stiffness=0.0, bend_damping=0.0)
    m_seg = b.body_mass[segs[1]]
    make_kinematic(b, segs[0])                       # drone end
    make_kinematic(b, segs[-1])                      # load end
    q = b.body_q[segs[-1]]                           # move the load-end segment down by delta (stretches the cable)
    b.body_q[segs[-1]] = wp.transform(wp.vec3(q.p[0], q.p[1], q.p[2] - delta), q.q)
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
    top_f, bot_f = [], []
    for k in range(n_steps):
        wp.capture_launch(cap.graph)
        if k >= n_steps - n_avg:
            lam = solver.joint_lambda_lin.numpy()
            top_f.append(np.linalg.norm(lam[rod_joints[0]])); bot_f.append(np.linalg.norm(lam[rod_joints[-1]]))
    # exact static: free segments are 1 .. n-2; the joint tension varies linearly, mean = k_chain * delta,
    # top joint carries + half the free weight, bottom joint - half
    W_free = (n_seg - 2) * m_seg * g
    T_mean = k_chain * delta
    return np.mean(top_f), T_mean + W_free / 2, np.mean(bot_f), T_mean - W_free / 2


print("stretched vertical cable, both END SEGMENTS kinematic (no ball joints)\n")
for n_seg in (10, 30, 50):
    for label, z_top in (("origin at MIDDLE", L / 2),):
        t, te, bt, be = run(n_seg, z_top)
        print(f"{n_seg:2d} seg, {label:<17} top {t:7.2f} N (exact {te:6.2f}, {100 * (t / te - 1):+6.2f}%)   "
              f"bottom {bt:7.2f} N (exact {be:6.2f}, {100 * (bt / be - 1):+6.2f}%)")
