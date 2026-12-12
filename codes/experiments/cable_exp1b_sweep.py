# Newton cable experiment 1b (SIM_MODEL_NOTES.md §0.6): tension accuracy sweep on the static hanging cable of
# experiment 1. One knob changed at a time from the baseline; tension = the solver's joint reaction (lambda).
# Run from codes/:  ../.venv/bin/python experiments/cable_exp1b_sweep.py
import numpy as np, warp as wp, newton, time
wp.config.quiet = True

L, d, rho_c, E, g = 30.0, 0.003, 970.0, 100e9, 9.81
A = np.pi * (d / 2) ** 2
dt, T_end, T_avg = 0.01, 8.0, 1.0          # run 8 s, average the tension over the last 1 s


def run(n_seg=30, m_load=10.0, iters=20, substeps=10):
    l_seg = L / n_seg
    b = newton.ModelBuilder()
    anchor = b.add_link(xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True)
    j_anchor = b.add_joint_free(child=anchor)
    b.add_shape_sphere(anchor, radius=0.1)
    rod = newton.Rod.create_straight(start=wp.vec3(0, 0, 0), direction=wp.vec3(0, 0, -1), length=L,
                                     segment_count=n_seg, radius=d / 2)
    cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
    segs, rod_joints = b.add_rod(rod=rod, cfg=cfg, stretch_stiffness=E * A / l_seg, stretch_damping=0.0,
                                 bend_stiffness=0.0, bend_damping=0.0, wrap_in_articulation=False)
    load_cfg = b.default_shape_cfg.copy(); load_cfg.density = m_load / (4 / 3 * np.pi * 0.2 ** 3)
    load = b.add_link(xform=wp.transform((0.0, 0.0, -L - 0.2), wp.quat_identity()))
    b.add_shape_sphere(load, radius=0.2, cfg=load_cfg)
    j_top = b.add_joint_ball(parent=anchor, child=segs[0],
                             child_xform=wp.transform(wp.vec3(0, 0, -0.5 * l_seg), wp.quat_identity()))
    j_bot = b.add_joint_ball(parent=segs[-1], child=load,
                             parent_xform=wp.transform(wp.vec3(0, 0, 0.5 * l_seg), wp.quat_identity()),
                             child_xform=wp.transform(wp.vec3(0, 0, 0.2), wp.quat_identity()))
    b.add_articulation(sorted([j_anchor, j_top, *rod_joints, j_bot]))
    b.color()
    model = b.finalize()
    m_cable = float(model.body_mass.numpy()[segs].sum())

    solver = newton.solvers.SolverVBD(model, iterations=iters)
    s = [model.state(), model.state()]
    ctl = model.control()

    def one_step():                         # one outer step = `substeps` solver steps (even count: s[0] is current)
        for i in range(substeps):
            s[i % 2].clear_forces()
            solver.step(s[i % 2], s[(i + 1) % 2], ctl, None, dt / substeps)

    assert substeps % 2 == 0
    one_step()                              # warm-up (allocations, compile) before capturing
    with wp.ScopedCapture() as cap:
        one_step()
    graph = cap.graph

    n_steps, n_avg = int(T_end / dt), int(T_avg / dt)
    top, bot = [], []
    wp.synchronize(); t0 = time.perf_counter()
    for k in range(n_steps):
        wp.capture_launch(graph)
        if k >= n_steps - n_avg:
            lam = solver.joint_lambda_lin.numpy()
            top.append(np.linalg.norm(lam[j_top])); bot.append(np.linalg.norm(lam[j_bot]))
    wp.synchronize()
    ms = (time.perf_counter() - t0) / n_steps * 1e3      # includes the per-step lambda copies during averaging
    T_top_exp, T_bot_exp = (m_load + m_cable) * g, m_load * g
    v_load = np.linalg.norm(s[0].body_qd.numpy()[load][:3])
    return dict(top=np.mean(top), top_err=100 * (np.mean(top) / T_top_exp - 1),
                bot=np.mean(bot), bot_err=100 * (np.mean(bot) / T_bot_exp - 1),
                top_osc=np.ptp(top), ratio=m_load / (m_cable / n_seg), v=v_load, ms=ms)


cases = [("baseline", {}),
         ("iters 50", dict(iters=50)), ("iters 100", dict(iters=100)), ("iters 200", dict(iters=200)),
         ("segments 10", dict(n_seg=10)),
         ("load 1 kg", dict(m_load=1.0)),
         ("substeps 40", dict(substeps=40)),
         ("seg 10 + sub 40", dict(n_seg=10, substeps=40))]

print("baseline: 30 segments, 10 kg load, 20 iterations, 10 substeps; tension = solver lambda, mean of last 1 s\n")
print(f"{'case':<17}{'mass ratio':>11}{'top [N]':>9}{'err %':>7}{'bottom [N]':>11}{'err %':>7}"
      f"{'top p-p [N]':>12}{'v_load':>8}{'ms/step':>9}")
for name, kw in cases:
    r = run(**kw)
    print(f"{name:<17}{r['ratio']:>11.0f}{r['top']:>9.1f}{r['top_err']:>+7.1f}{r['bot']:>11.1f}{r['bot_err']:>+7.1f}"
          f"{r['top_osc']:>12.2f}{r['v']:>8.4f}{r['ms']:>9.2f}")
