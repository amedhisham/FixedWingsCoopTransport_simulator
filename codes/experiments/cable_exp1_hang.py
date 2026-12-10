# Newton cable experiment 1 (SIM_MODEL_NOTES.md §0.6). Run from codes/:  ../.venv/bin/python experiments/cable_exp1_hang.py
# Experiment 1: static hanging cable. Top end: kinematic anchor (stand-in for an aircraft). Bottom: 10 kg load
# (sphere) on a ball joint. Expect: load settles at z ~ -L, top tension ~ (m_load + m_cable) g.
import numpy as np, warp as wp, newton, time
wp.config.quiet = True

L, n_seg, d = 30.0, 30, 0.003            # cable length, segments, diameter
rho_c = 970.0                            # Dyneema-like density [kg/m^3]
E = 100e9                                # Young's modulus [Pa] (Dyneema ~ 100 GPa)
A = np.pi * (d / 2) ** 2
m_load, g = 10.0, 9.81
dt, substeps, iters, T_end = 0.01, 10, 20, 6.0
l_seg = L / n_seg
k_stretch = E * A / l_seg                # per-joint stretch stiffness [N/m] (EA / segment length)

b = newton.ModelBuilder()                # gravity default -9.81 z
anchor = b.add_link(xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()), is_kinematic=True, label="anchor")
j_anchor = b.add_joint_free(child=anchor, label="anchor_root")   # root of the tree (world -> anchor)
b.add_shape_sphere(anchor, radius=0.1)

rod = newton.Rod.create_straight(start=wp.vec3(0, 0, 0), direction=wp.vec3(0, 0, -1), length=L,
                                 segment_count=n_seg, radius=d / 2)
cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
segs, rod_joints = b.add_rod(rod=rod, cfg=cfg, stretch_stiffness=k_stretch, stretch_damping=0.0,
                             bend_stiffness=0.0, bend_damping=0.0, wrap_in_articulation=False, label="cable")
load_cfg = b.default_shape_cfg.copy(); load_cfg.density = m_load / (4 / 3 * np.pi * 0.2 ** 3)
load = b.add_link(xform=wp.transform((0.0, 0.0, -L - 0.2), wp.quat_identity()), label="load")
b.add_shape_sphere(load, radius=0.2, cfg=load_cfg)

# segment local frame: +Z along the tangent, origin at the segment centre ("com")
top_local = wp.transform(wp.vec3(0, 0, -0.5 * l_seg), wp.quat_identity())
bot_local = wp.transform(wp.vec3(0, 0, 0.5 * l_seg), wp.quat_identity())
j_top = b.add_joint_ball(parent=anchor, child=segs[0], child_xform=top_local, label="top")
j_bot = b.add_joint_ball(parent=segs[-1], child=load, parent_xform=bot_local,
                         child_xform=wp.transform(wp.vec3(0, 0, 0.2), wp.quat_identity()), label="bottom")
b.add_articulation(sorted([j_anchor, j_top, *rod_joints, j_bot]), label="tether")   # anchor -> segments -> load (one tree)
b.color()
model = b.finalize()

m_cable = model.body_mass.numpy()[segs].sum()
print(f"segments {n_seg}, l_seg {l_seg} m, k_stretch {k_stretch:.3g} N/m, cable mass {m_cable:.3f} kg "
      f"(expected {rho_c * A * L:.3f}), load mass {model.body_mass.numpy()[load]:.2f} kg")

solver = newton.solvers.SolverVBD(model, iterations=iters)
s0, s1, ctl = model.state(), model.state(), model.control()
# (no eval_fk: identity joint angles would flip the chain upward; keep the builder poses)

def seg_ends(q, i):
    X = wp.transform(wp.vec3(*q[i][:3]), wp.quat(*q[i][3:]))
    return (np.array(wp.transform_point(X, wp.vec3(0, 0, -0.5 * l_seg))),
            np.array(wp.transform_point(X, wp.vec3(0, 0, 0.5 * l_seg))))

n_steps = int(T_end / dt)
t0 = time.perf_counter()
for k in range(n_steps):
    for _ in range(substeps):
        s0.clear_forces()
        solver.step(s0, s1, ctl, None, dt / substeps)
        s0, s1 = s1, s0
    if (k + 1) % 100 == 0:
        q = s0.body_q.numpy(); qd = s0.body_qd.numpy()
        z_load = q[load][2]
        # tension from the stretch of the joint gaps: joint i connects seg i end to seg i+1 start
        gaps = [np.linalg.norm(seg_ends(q, segs[i])[1] - seg_ends(q, segs[i + 1])[0]) for i in range(n_seg - 1)]
        top_gap = np.linalg.norm(seg_ends(q, segs[0])[0] - q[anchor][:3])
        
        print(f"t={(k+1)*dt:5.1f}s  z_load={z_load:8.3f}  v_load={np.linalg.norm(qd[load][:3]):.4f}  "
              f"top gap {top_gap*1e3:.3f} mm  rod gaps first/last {gaps[0]*1e3:.4f}/{gaps[-1]*1e3:.4f} mm  "
              f"k*gap first/last {k_stretch*gaps[0]:.1f}/{k_stretch*gaps[-1]:.1f} N")
wp.synchronize()
print(f"wall {time.perf_counter()-t0:.1f} s for {n_steps} steps ({substeps} substeps)")
print(f"expected tension top {(m_load + m_cable) * g:.1f} N, bottom {m_load * g:.1f} N")

q = s0.body_q.numpy()
gaps = np.array([np.linalg.norm(seg_ends(q, segs[i])[1] - seg_ends(q, segs[i + 1])[0]) for i in range(n_seg - 1)])
m_seg = model.body_mass.numpy()[segs[0]]
expected = np.array([(m_load + m_seg * (n_seg - 1 - i)) * g for i in range(n_seg - 1)])   # joint i carries segs below + load
print("tension profile k*gap [N], top -> bottom (every 7th joint):", np.round(k_stretch * gaps[::7], 1))
print("expected (static)                                        :", np.round(expected[::7], 1))
print(f"total stretch {gaps.sum()*1e3:.2f} mm, expected T L/(EA) ~ {(m_load*g)*L/(E*A)*1e3:.2f} mm; load z {q[load][2]:.4f} (unstretched -30.2)")
lam = solver.joint_lambda_lin.numpy()
print("solver joint_lambda_lin |.| top ball, rod joints (every 7th), bottom ball:",
      round(float(np.linalg.norm(lam[j_top])), 1), np.round(np.linalg.norm(lam[rod_joints], axis=1)[::7], 1),
      round(float(np.linalg.norm(lam[j_bot])), 1))
