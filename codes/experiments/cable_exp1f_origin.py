# Newton cable experiment 1f: is the end-force error caused by the distance from the origin?
# Vertical cable, BOTH ends kinematic (fixed), ends separated by L + delta so the cable is stretched to a known
# tension. Same cable run with the origin at the top, the middle and the bottom; compare the end forces (lambda)
# with the exact static values. Run from codes/:  ../.venv/bin/python experiments/cable_exp1f_origin.py
import numpy as np, warp as wp, newton
wp.config.quiet = True

L, d, rho_c, E, g = 30.0, 0.003, 970.0, 100e9, 9.81
A = np.pi * (d / 2) ** 2
EA = E * A
T_mean = 100.0                                # target mean tension [N]
delta = T_mean * L / EA                       # extra separation for that tension (stretch = T L / EA)
dt, substeps, iters, T_end, T_avg = 0.01, 10, 20, 8.0, 1.0


def run(n_seg, z_top, joint_ke=None):
    """Top end at z_top, bottom end at z_top - L - delta."""
    l_seg = L / n_seg
    z_bot = z_top - L - delta
    b = newton.ModelBuilder()
    top = b.add_link(xform=wp.transform((0.0, 0.0, z_top), wp.quat_identity()), is_kinematic=True)
    j_top_root = b.add_joint_free(child=top)
    rod = newton.Rod.create_straight(start=wp.vec3(0, 0, z_top), direction=wp.vec3(0, 0, -1), length=L,
                                     segment_count=n_seg, radius=d / 2)
    cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
    segs, rod_joints = b.add_rod(rod=rod, cfg=cfg, stretch_stiffness=EA / l_seg, stretch_damping=0.0,
                                 bend_stiffness=0.0, bend_damping=0.0, wrap_in_articulation=False)
    j_top = b.add_joint_ball(parent=top, child=segs[0],
                             child_xform=wp.transform(wp.vec3(0, 0, -0.5 * l_seg), wp.quat_identity()))
    b.add_articulation(sorted([j_top_root, j_top, *rod_joints]))
    bot = b.add_link(xform=wp.transform((0.0, 0.0, z_bot), wp.quat_identity()), is_kinematic=True)
    j_bot_root = b.add_joint_free(child=bot)
    b.add_articulation([j_bot_root])
    # loop-closing joint (bottom anchor -> last segment end), outside the articulations
    j_bot = b.add_joint_ball(parent=bot, child=segs[-1],
                             child_xform=wp.transform(wp.vec3(0, 0, 0.5 * l_seg), wp.quat_identity()))
    b.color()
    model = b.finalize()
    W = float(model.body_mass.numpy()[segs].sum()) * g          # cable weight

    solver = newton.solvers.SolverVBD(model, iterations=iters, rigid_joint_linear_ke=joint_ke)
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
            top_f.append(np.linalg.norm(lam[j_top])); bot_f.append(np.linalg.norm(lam[j_bot]))
    # exact static: tension varies linearly along the cable; mean = EA * delta / L; ends = mean +- W/2
    T_top_exact, T_bot_exact = T_mean + W / 2, T_mean - W / 2
    return np.mean(top_f), T_top_exact, np.mean(bot_f), T_bot_exact


print(f"stretched vertical cable, both ends fixed; mean tension {T_mean} N (delta = {delta * 1e3:.2f} mm)\n")
for joint_ke in (None, 1e7, 1e9):
    print(f"end ball joints stiffness: {'default 1e5' if joint_ke is None else f'{joint_ke:.0e}'} N/m")
    for n_seg in (10, 30):
        for label, z_top in (("origin at TOP", 0.0), ("origin at BOTTOM", L + delta)):
            t, te, bt, be = run(n_seg, z_top, joint_ke)
            print(f"  {n_seg:2d} seg, {label:<17} top {t:7.2f} N (exact {te:6.2f}, {100 * (t / te - 1):+5.1f}%)   "
                  f"bottom {bt:7.2f} N (exact {be:6.2f}, {100 * (bt / be - 1):+5.1f}%)")
