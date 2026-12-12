# Newton cable experiment 1g: "fix 1" = no end ball joints. The first and last rod segments themselves are
# kinematic (zero mass and inertia, as in Newton's cantilever example) and we hold them; the cable in between is
# connected to them only through the rod's own joints. Cable stretched by delta between the two ends: exact
# tension known. Origin at the top, middle or bottom.
# 1h: segment-count sweep with the origin at the middle; also the excess per joint along the cable. Run from codes/:
#   ../.venv/bin/python experiments/cable_exp1g_kinematic_ends.py
import numpy as np, warp as wp, newton
wp.config.quiet = True

L, d, rho_c, E, g = 30.0, 0.003, 970.0, 100e9, 9.81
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
    lam = np.linalg.norm(solver.joint_lambda_lin.numpy()[rod_joints], axis=1)
    exact = np.array([T_mean + W_free / 2 - i * m_seg * g for i in range(n_seg - 1)])   # joint i carries i fewer free segments below the top
    return np.mean(top_f), T_mean + W_free / 2, np.mean(bot_f), T_mean - W_free / 2, lam - exact, m_seg * g


print("stretched cable, both end segments kinematic, origin at the middle, 20 iterations, 10 substeps\n")
print(f"{'seg':>4}{'top err N':>11}{'bot err N':>11}{'top-bot':>9}{'exact':>7}{'ratio':>7}{'seg weight N':>13}{'excess/joint N':>15}")
for n in (5, 10, 15, 20, 25, 30, 35, 40, 45, 50):
    t, te, bt, be, ex, w = run(n, L / 2)
    slope = -np.polyfit(np.arange(len(ex)), ex, 1)[0]                 # excess lost per joint going down
    print(f"{n:>4}{t - te:>+11.2f}{bt - be:>+11.2f}{t - bt:>9.2f}{te - be:>7.2f}{(t - bt) / (te - be):>7.2f}{w:>13.4f}{slope:>15.4f}")
