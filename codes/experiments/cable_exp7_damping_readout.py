# Newton cable experiment 7: where to apply the cable damping (CABLE_SIMULATION_NOTES.md §12d point 7, §13).
# Same cable as exp 5 (re-centred every step), sagging (exact end tension 0.570 N) and taut (~100 N), at rest and then
# flying at ~25 m/s. Newton's own stretch_damping off / on (44 N s/m per joint, tau = 0.0045 s), and two readouts:
# lambda alone, and lambda + c * (stretch rate of the end joint).
# Run from codes/:  ../.venv/bin/python experiments/cable_exp7_damping_readout.py
import numpy as np, warp as wp, newton
wp.config.quiet = True

L, S, n_free, l_hold = 30.0, 20.0, 30, 0.1
d, rho_c, E, g = 0.002, 1140.0, 3e9, 9.81
EA = E * np.pi * (d / 2) ** 2
dt, substeps, iters, T_settle, T_fly = 0.01, 10, 20, 10.0, 10.0
k_joint = (n_free + 1) * EA / L
V = np.array([22.0, 10.0, 6.0])
MODES = {"fixed": 0, "exact": 1, "1 m grid": 2}


@wp.kernel
def new_origin(p1: wp.array(dtype=wp.vec3), o: wp.array(dtype=wp.vec3), shift: wp.array(dtype=wp.vec3), mode: int):
    m = 0.5 * (p1[0] + p1[1]) - o[0]
    s = wp.vec3(0.0, 0.0, 0.0)
    if mode == 1:
        s = m
    if mode == 2:
        s = wp.vec3(wp.round(m[0]), wp.round(m[1]), wp.round(m[2]))
    shift[0] = s
    o[0] = o[0] + s


@wp.kernel
def shift_bodies(q: wp.array(dtype=wp.transform), q_prev: wp.array(dtype=wp.transform), shift: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q[i] = wp.transform(wp.transform_get_translation(q[i]) - shift[0], wp.transform_get_rotation(q[i]))
    q_prev[i] = wp.transform(wp.transform_get_translation(q_prev[i]) - shift[0], wp.transform_get_rotation(q_prev[i]))


@wp.kernel
def move_holders(q: wp.array(dtype=wp.transform), qd: wp.array(dtype=wp.spatial_vector), idx: wp.array(dtype=int),
                 tip: wp.array(dtype=wp.vec3), quat: wp.array(dtype=wp.quat), p0: wp.array(dtype=wp.vec3),
                 v0: wp.array(dtype=wp.vec3), p1: wp.array(dtype=wp.vec3), v1: wp.array(dtype=wp.vec3),
                 o: wp.array(dtype=wp.vec3), s: float, h: float):
    i = wp.tid()
    a = p0[i] - o[0]
    b = p1[i] - o[0]
    s2 = s * s
    s3 = s2 * s
    x = (2.0*s3 - 3.0*s2 + 1.0) * a + (s3 - 2.0*s2 + s) * h * v0[i] + (3.0*s2 - 2.0*s3) * b + (s3 - s2) * h * v1[i]
    v = (6.0*s2 - 6.0*s) / h * (a - b) + (3.0*s2 - 4.0*s + 1.0) * v0[i] + (3.0*s2 - 2.0*s) * v1[i]
    q[idx[i]] = wp.transform(x + tip[i], quat[i])          # tip: holder centre relative to the attachment point
    qd[idx[i]] = wp.spatial_vector(v, wp.vec3(0.0, 0.0, 0.0))


@wp.kernel
def set_velocity(qd: wp.array(dtype=wp.spatial_vector), v: wp.vec3):
    qd[wp.tid()] = wp.spatial_vector(v, wp.vec3(0.0, 0.0, 0.0))


def run(pts, mode, stretch):
    up = np.array([0, 0, l_hold])
    b = newton.ModelBuilder()
    cfg = b.default_shape_cfg.copy(); cfg.density = rho_c
    rod = newton.Rod([wp.vec3(*p) for p in [pts[0] + up, *pts, pts[-1] + up]], radius=d / 2)
    segs, joints = b.add_rod(rod=rod, cfg=cfg, stretch_stiffness=k_joint, stretch_damping=CN,
                             bend_stiffness=0.0, bend_damping=0.0)
    for sb in (segs[0], segs[-1]):
        b.body_mass[sb] = 0.0; b.body_inv_mass[sb] = 0.0
        b.body_inertia[sb] = wp.mat33(0.0); b.body_inv_inertia[sb] = wp.mat33(0.0)
    for sb in segs[1:-1]:
        I = np.array(b.body_inertia[sb]).reshape(3, 3); I[2, 2] = max(I[2, 2], 1e-6)
        b.body_inertia[sb] = wp.mat33(*I.flatten()); b.body_inv_inertia[sb] = wp.mat33(*np.linalg.inv(I).flatten())
    b.color()
    model = b.finalize()
    solver = newton.solvers.SolverVBD(model, iterations=iters)
    st = [model.state(), model.state()]
    ctl = model.control()
    hold = [segs[0], segs[-1]]
    q0 = st[0].body_q.numpy()[hold]
    start = np.array([0.0, 0.0, 1000.0])
    ends = np.stack([pts[0], pts[-1] - np.array([0, 0, stretch])])             # local ends
    vec = lambda x: wp.array(np.asarray(x, dtype=np.float32), dtype=wp.vec3)
    idx = wp.array(hold, dtype=int); quat = wp.array(q0[:, 3:], dtype=wp.quat)
    tip = vec(q0[:, :3] - np.stack([pts[0], pts[-1]]))
    P0, V0, P1, V1 = vec(ends + start), vec(np.zeros((2, 3))), vec(ends + start), vec(np.zeros((2, 3)))
    o, shift = vec([start]), vec([[0, 0, 0]])

    def one_step():
        wp.launch(new_origin, dim=1, inputs=[P1, o, shift, mode])
        wp.launch(shift_bodies, dim=model.body_count, inputs=[st[0].body_q, solver.body_q_prev, shift])
        for i in range(substeps):
            wp.launch(move_holders, dim=2, inputs=[st[i % 2].body_q, st[i % 2].body_qd, idx, tip, quat,
                                                   P0, V0, P1, V1, o, (i + 1) / substeps, dt])
            st[i % 2].clear_forces()
            solver.step(st[i % 2], st[(i + 1) % 2], ctl, None, dt / substeps)

    one_step()
    with wp.ScopedCapture() as cap:
        one_step()
    ns, nf = int(T_settle / dt), int(T_fly / dt)
    lam = np.zeros((ns + nf, 4)); XP=model.joint_X_p.numpy(); XC=model.joint_X_c.numpy()
    def rotq(qq,v): u=qq[:3]; return v+2*np.cross(u,np.cross(u,v)+qq[3]*v)
    for k in range(ns + nf):
        j = k - ns
        if j == 0:
            wp.launch(set_velocity, dim=model.body_count, inputs=[st[0].body_qd, wp.vec3(*V)])
            V0.assign(np.tile(V, (2, 1)).astype(np.float32)); V1.assign(V0)
        if j >= 0:
            P0.assign((ends + start + V * j * dt).astype(np.float32))
            P1.assign((ends + start + V * (j + 1) * dt).astype(np.float32))
        wp.capture_launch(cap.graph)
        lv = solver.joint_lambda_lin.numpy(); q = st[0].body_q.numpy(); qd = st[0].body_qd.numpy(); out=[]
        for jj,pa in ((joints[0],segs[0]),(joints[-1],segs[-2])):
            def av(b_,X):
                r=rotq(q[b_,3:],X[:3]); return qd[b_,:3]+np.cross(qd[b_,3:],r)
            dv=av(pa+1,XC[jj])-av(pa,XP[jj]); rot=rotq(q[pa,3:],rotq(XP[jj,3:],lv[jj]))
            out.append((np.linalg.norm(rot),np.linalg.norm(rot+CJ*dv)))
        lam[k]=out[0]+out[1]
    return lam, ns


lo, hi = 0.5, 1e3
for _ in range(200):
    a = 0.5 * (lo + hi)
    lo, hi = (a, hi) if 2 * a * np.sinh(S / (2 * a)) > L else (lo, a)
arc = np.linspace(-L / 2, L / 2, n_free + 1)
z_c = np.sqrt(a * a + arc * arc)
sag = np.stack([a * np.arcsinh(arc / a), 0 * arc, z_c - z_c.mean()], axis=1)
taut = np.stack([0 * arc, 0 * arc, np.linspace(L / 2, -L / 2, n_free + 1)], axis=1)

CJ=.0045*k_joint
for name, pts, stretch in (("sag 0.570", sag, 0.0),("taut", taut, 100.0*L/EA)):
    for CN in (0.,CJ):
        lam,ns=run(pts,1,stretch)
        for w,sl in (("rest",slice(ns-300,ns)),("fly",slice(-300,None))):
            print(name,"newton damping",round(CN,1),w,"elastic mean",lam[sl][:,[0,2]].mean(0).round(3),"std",lam[sl][:,[0,2]].std(0).round(3),"| with c*dv mean",lam[sl][:,[1,3]].mean(0).round(3),"std",lam[sl][:,[1,3]].std(0).round(3),flush=True)
