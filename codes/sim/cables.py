import numpy as np
import warp as wp
import newton
from .load import Load


# Kinematic body: Newton never moves it, we set its pose. Used for the holders.
def make_kinematic(b, body):
    b.body_mass[body] = 0.0
    b.body_inv_mass[body] = 0.0
    b.body_inertia[body] = wp.mat33(0.0)
    b.body_inv_inertia[body] = wp.mat33(0.0)


# One Newton cable per carrier (CABLE_SIMULATION_NOTES.md §12d), straight from the load attachment a to the carrier c.
# a_np, c_np: world positions, shape (N_env * n_air, 3). Each cable gets its own origin (its midpoint).
# Segments of one cable, in order: load holder, n_seg free segments, carrier holder.
def build_cables(cable, a_np, c_np, g, device):
    L, n_seg, l_hold = cable["L"], cable["n_seg"], cable["l_hold"]
    l_seg = L / n_seg
    EA = cable["E"] * np.pi * (cable["d"] / 2) ** 2
    k_joint = (n_seg + 1) * EA / L                 # n_seg + 1 joints in series stretch like the whole cable
    up = np.array([0.0, 0.0, 1.0])

    b = newton.ModelBuilder(gravity=(0.0, 0.0, -g))
    cfg = b.default_shape_cfg.copy()
    cfg.density = cable["rho"]

    origins, first_body, first_joint = [], [], []
    for a_w, c_w in zip(a_np, c_np):
        o = 0.5 * (a_w + c_w)                      # this cable's origin
        a, c = a_w - o, c_w - o                    # local end positions
        dist = np.linalg.norm(c - a)
        assert dist > 0.999 * L, "cable starts slack: straight start not valid"
        t = (c - a) / dist                         # direction, load -> carrier

        # unstretched cable along t, plus the two holders pointing up
        nodes = [a + i * l_seg * t for i in range(n_seg + 1)]
        points = [a - l_hold * up, *nodes, nodes[-1] + l_hold * up]
        rod = newton.Rod([wp.vec3(*x) for x in points], radius=cable["d"] / 2)
        segs, joints = b.add_rod(rod=rod, cfg=cfg, stretch_stiffness=k_joint, stretch_damping=0.0,
                                 bend_stiffness=0.0, bend_damping=0.0)

        # spread the free segments evenly between a and c (= uniform stretch), carrier holder's tip on c
        for i, s in enumerate(segs[1:-1]):
            b.body_q[s] = wp.transform(wp.vec3(*(a + (i + 0.5) / n_seg * (c - a))), b.body_q[s].q)
            I = np.array(b.body_inertia[s]).reshape(3, 3)
            I[2, 2] = max(I[2, 2], 1e-6)           # inertia about its own axis ~ 0: small floor, else NaN
            b.body_inertia[s] = wp.mat33(*I.flatten())
            b.body_inv_inertia[s] = wp.mat33(*np.linalg.inv(I).flatten())
        b.body_q[segs[-1]] = wp.transform(wp.vec3(*(c + 0.5 * l_hold * up)), b.body_q[segs[-1]].q)
        make_kinematic(b, segs[0])
        make_kinematic(b, segs[-1])

        origins.append(o)
        first_body.append(segs[0])
        first_joint.append(joints[0])

    b.color()                                      # VBD solves the segments in independent groups ("colours")
    return b.finalize(device=device), np.array(origins), np.array(first_body), np.array(first_joint)

# Everything the cable kernels need. One value per cable: shape (N_env, n_air). Ends: a on the load, c on the carrier.
@wp.struct
class Cables:
    first_body: wp.array2d(dtype=int)        # index of the cable's first body (load holder) in Newton
    first_joint: wp.array2d(dtype=int)       # index of its first joint (load holder - first free segment)
    n_seg: int                               # free segments
    l_hold: float                            # holder length
    c_joint: float                           # damping per joint [N s/m]
    o: wp.array2d(dtype=wp.vec3)             # origin, world
    a0: wp.array2d(dtype=wp.vec3)            # load end at step k: position, velocity (world)
    va0: wp.array2d(dtype=wp.vec3)
    a1: wp.array2d(dtype=wp.vec3)            # load end at step k+1
    va1: wp.array2d(dtype=wp.vec3)
    c0: wp.array2d(dtype=wp.vec3)            # carrier end at step k
    vc0: wp.array2d(dtype=wp.vec3)
    c1: wp.array2d(dtype=wp.vec3)            # carrier end at step k+1
    vc1: wp.array2d(dtype=wp.vec3)


# Once per step, after carriers and load have moved: new cable ends, then move the origin to the new midpoint (§12d 4).
@wp.kernel
def update_ends(C: Cables, L: Load, p: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
                body_q: wp.array(dtype=wp.transform), body_q_prev: wp.array(dtype=wp.transform)):
    e, i = wp.tid()

    # the old "new" ends become the start of this step
    C.a0[e, i] = C.a1[e, i]
    C.va0[e, i] = C.va1[e, i]
    C.c0[e, i] = C.c1[e, i]
    C.vc0[e, i] = C.vc1[e, i]

    # new ends, from the load and carrier states
    C.a1[e, i] = L.p[e] + L.R[e] @ L.b[i]
    C.va1[e, i] = L.v[e] + L.R[e] @ wp.cross(L.omega[e], L.b[i])
    C.c1[e, i] = p[e, i]
    C.vc1[e, i] = v[e, i]

    # move the origin, and subtract the same shift from every segment: position now AND previous position
    shift = 0.5 * (C.a1[e, i] + C.c1[e, i]) - C.o[e, i]
    C.o[e, i] = C.o[e, i] + shift
    for s in range(C.n_seg + 2):
        b = C.first_body[e, i] + s
        X = body_q[b]
        X_prev = body_q_prev[b]
        body_q[b] = wp.transform(wp.transform_get_translation(X) - shift, wp.transform_get_rotation(X))
        body_q_prev[b] = wp.transform(wp.transform_get_translation(X_prev) - shift, wp.transform_get_rotation(X_prev))

# Cubic path between (p0, v0) and (p1, v1), at fraction s of the step dt (§12d 3b): position and velocity.
@wp.func
def cubic(s: float, dt: float, p0: wp.vec3, v0: wp.vec3, p1: wp.vec3, v1: wp.vec3):
    s2 = s * s
    s3 = s2 * s
    x = (2.0 * s3 - 3.0 * s2 + 1.0) * p0 + (s3 - 2.0 * s2 + s) * dt * v0 \
        + (3.0 * s2 - 2.0 * s3) * p1 + (s3 - s2) * dt * v1
    v = (6.0 * s2 - 6.0 * s) / dt * (p0 - p1) + (3.0 * s2 - 4.0 * s + 1.0) * v0 + (3.0 * s2 - 2.0 * s) * v1
    return x, v

# Before every Newton substep: put both holders where the path says. s = fraction of the step at the substep's end.
@wp.kernel
def move_holders(C: Cables, body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector),
                 s: float, dt: float):
    e, i = wp.tid()
    o = C.o[e, i]
    b_load = C.first_body[e, i]
    b_carrier = b_load + C.n_seg + 1
    half = wp.vec3(0.0, 0.0, 0.5 * C.l_hold)            # holder tip to holder centre
    zero3 = wp.vec3(0.0, 0.0, 0.0)

    x_a, v_a = cubic(s, dt, C.a0[e, i] - o, C.va0[e, i], C.a1[e, i] - o, C.va1[e, i])
    x_c, v_c = cubic(s, dt, C.c0[e, i] - o, C.vc0[e, i], C.c1[e, i] - o, C.vc1[e, i])

    body_q[b_load] = wp.transform(x_a - half, wp.transform_get_rotation(body_q[b_load]))
    body_q[b_carrier] = wp.transform(x_c + half, wp.transform_get_rotation(body_q[b_carrier]))
    body_qd[b_load] = wp.spatial_vector(v_a, zero3)
    body_qd[b_carrier] = wp.spatial_vector(v_c, zero3)

# World velocity of a joint anchor fixed to a body (X_local: the joint frame in the body).
@wp.func
def anchor_velocity(X: wp.transform, qd: wp.spatial_vector, X_local: wp.transform):
    r = wp.quat_rotate(wp.transform_get_rotation(X), wp.transform_get_translation(X_local))
    return wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), r)


# Force in joint j between bodies b and b + 1, world, pointing from b to b + 1 when the cable pulls (§12d 7):
# elastic part (Newton's lambda) + damping c * (speed at which the joint opens).
@wp.func
def joint_force(j: int, b: int, c: float, lam: wp.array(dtype=wp.vec3), X_p: wp.array(dtype=wp.transform),
                X_c: wp.array(dtype=wp.transform), body_q: wp.array(dtype=wp.transform),
                body_qd: wp.array(dtype=wp.spatial_vector)):
    q = wp.transform_get_rotation(body_q[b]) * wp.transform_get_rotation(X_p[j])     # joint axes -> world
    v_open = anchor_velocity(body_q[b + 1], body_qd[b + 1], X_c[j]) - anchor_velocity(body_q[b], body_qd[b], X_p[j])
    return wp.quat_rotate(q, lam[j]) + c * v_open


# A cable can pull but not push: zero the force if it points against the cable direction (load -> carrier), which is
# the axis (+z) of the end segment.
@wp.func
def pull_only(f: wp.vec3, segment: wp.transform):
    t = wp.quat_rotate(wp.transform_get_rotation(segment), wp.vec3(0.0, 0.0, 1.0))
    if wp.dot(f, t) < 0.0:
        return wp.vec3(0.0, 0.0, 0.0)
    return f

# Once per step, after the substeps: cable forces on the load (f_load) and on the carriers (f_carrier), world.
@wp.kernel
def read_forces(C: Cables, lam: wp.array(dtype=wp.vec3), X_p: wp.array(dtype=wp.transform),
                X_c: wp.array(dtype=wp.transform), body_q: wp.array(dtype=wp.transform),
                body_qd: wp.array(dtype=wp.spatial_vector),
                f_load: wp.array2d(dtype=wp.vec3), f_carrier: wp.array2d(dtype=wp.vec3)):
    e, i = wp.tid()
    b = C.first_body[e, i]
    j = C.first_joint[e, i]
    f_a = joint_force(j, b, C.c_joint, lam, X_p, X_c, body_q, body_qd)
    f_c = joint_force(j + C.n_seg, b + C.n_seg, C.c_joint, lam, X_p, X_c, body_q, body_qd)
    f_load[e, i] = pull_only(f_a, body_q[b + 1])                  # first free segment
    f_carrier[e, i] = -pull_only(f_c, body_q[b + C.n_seg])        # last free segment

# Once per step, after read_forces: velocity correction (§12d 6), v += dt/2 (f_new - f_old) / m, for the load and its
# carriers. The step used f_old throughout; this replaces it by the average of f_old and f_new.
@wp.kernel
def correct_velocities(C: Cables, L: Load, v: wp.array2d(dtype=wp.vec3), f_carrier: wp.array2d(dtype=wp.vec3),
                       f_load_old: wp.array2d(dtype=wp.vec3), f_carrier_old: wp.array2d(dtype=wp.vec3),
                       v_hist: wp.array3d(dtype=wp.vec3), done: wp.array(dtype=int),
                       k: int, dt: float, m_carrier: float):
    e = wp.tid()
    if done[e] == 1:                                    # frozen environment: nothing to correct
        return
    n = v.shape[1]

    # load: sum of the force changes and of their torques (body frame)
    R_T = wp.transpose(L.R[e])
    dF = wp.vec3(0.0, 0.0, 0.0)
    dtau = wp.vec3(0.0, 0.0, 0.0)
    for i in range(n):
        df = L.f_cable[e, i] - f_load_old[e, i]
        dF += df
        dtau += wp.cross(L.b[i], R_T @ df)
    L.v[e] = L.v[e] + 0.5 * dt / L.m * dF
    L.omega[e] = L.omega[e] + 0.5 * dt * (L.I_B_inv @ dtau)
    L.v_hist[k + 1, e] = L.v[e]
    L.omega_hist[k + 1, e] = L.omega[e]

    for i in range(n):
        # carrier i: cable at the CoM, so velocity only
        v[e, i] = v[e, i] + 0.5 * dt / m_carrier * (f_carrier[e, i] - f_carrier_old[e, i])
        v_hist[k + 1, e, i] = v[e, i]
        # the next cubic path starts from the corrected velocities
        C.va1[e, i] = L.v[e] + L.R[e] @ wp.cross(L.omega[e], L.b[i])
        C.vc1[e, i] = v[e, i]

# Python side: owns the Newton cables and runs them once per step, after the carriers and the load have moved (§12d).
# L, p, v, f_carrier, v_hist, done are main's arrays (shared, not copied). Writes L.f_cable and f_carrier.
class CableSim:
    def __init__(self, cable, L, p, v, f_carrier, v_hist, done, dt, g, m_carrier, device,
                 substeps=10, iterations=20, T_settle=3.0):
        assert substeps % 2 == 0, "even number: the result must end in self.states[0]"
        self.L, self.p, self.v, self.f_carrier, self.v_hist, self.done = L, p, v, f_carrier, v_hist, done
        self.dt, self.m_carrier, self.device = dt, m_carrier, device
        self.substeps, self.dim = substeps, p.shape                     # (N_env, n_air)

        # cable ends in the world: a on the load, c on the carriers
        a = L.p.numpy()[:, None, :] + np.einsum("exy,iy->eix", L.R.numpy(), L.b.numpy())
        c = p.numpy()
        self.model, o, first_body, first_joint = build_cables(cable, a.reshape(-1, 3), c.reshape(-1, 3), g, device)
        self.solver = newton.solvers.SolverVBD(self.model, iterations=iterations)
        self.states = [self.model.state(), self.model.state()]
        self.control = self.model.control()

        def vec(x):
            return wp.array(np.asarray(x, dtype=np.float32).reshape(*self.dim, 3), dtype=wp.vec3, device=device)

        def index(x):
            return wp.array(np.asarray(x, dtype=np.int32).reshape(self.dim), dtype=int, device=device)

        EA = cable["E"] * np.pi * (cable["d"] / 2) ** 2
        C = Cables()
        C.first_body, C.first_joint = index(first_body), index(first_joint)
        C.n_seg, C.l_hold = cable["n_seg"], cable["l_hold"]
        C.c_joint = cable["tau"] * (cable["n_seg"] + 1) * EA / cable["L"]         # c = tau * k_joint
        C.o = vec(o)
        C.a0, C.a1, C.c0, C.c1 = vec(a), vec(a), vec(c), vec(c)
        C.va0, C.va1, C.vc0, C.vc1 = (vec(np.zeros_like(c)) for _ in range(4))
        self.C = C
        self.f_load_old = wp.zeros(self.dim, dtype=wp.vec3, device=device)
        self.f_carrier_old = wp.zeros(self.dim, dtype=wp.vec3, device=device)

        self.start_up(T_settle)
    # World points along every cable, load end -> carrier end, for the replay: (N_env, n_air, n_seg + 2, 3).
    # Crashed environments keep their last shape, moved to where the load stopped.
    def shape(self):
        q = self.states[0].body_q.numpy()[:, :3].reshape(*self.dim, -1, 3)
        x = q + self.C.o.numpy()[:, :, None, :]
        crashed = self.done.numpy() == 1
        if crashed.any():
            last = self.last_shape[crashed]
            x[crashed] = last + (self.C.a1.numpy()[crashed] - last[:, :, 0])[:, :, None, :]
        self.last_shape = x
        return x.copy()
    
    # One step of the cables: new ends, 10 Newton substeps, new forces
    def cable_step(self):
        wp.copy(self.f_load_old, self.L.f_cable)
        wp.copy(self.f_carrier_old, self.f_carrier)
        s = self.states
        wp.launch(update_ends, dim=self.dim, device=self.device,
                  inputs=[self.C, self.L, self.p, self.v, s[0].body_q, self.solver.body_q_prev])
        for i in range(self.substeps):
            now, new = s[i % 2], s[(i + 1) % 2]
            wp.launch(move_holders, dim=self.dim, device=self.device,
                      inputs=[self.C, now.body_q, now.body_qd, (i + 1) / self.substeps, self.dt])
            now.clear_forces()
            self.solver.step(now, new, self.control, None, self.dt / self.substeps)
        wp.launch(read_forces, dim=self.dim, device=self.device,
                  inputs=[self.C, self.solver.joint_lambda_lin, self.model.joint_X_p, self.model.joint_X_c,
                          s[0].body_q, s[0].body_qd, self.L.f_cable, self.f_carrier])

    # Before t = 0 (§12d 1): let the cables settle with the ends at rest, then give every segment its velocity
    def start_up(self, T_settle):
        keep = [(x, wp.clone(x)) for x in (self.L.v, self.L.omega, self.v)]
        for x, _ in keep:
            x.zero_()
        self.cable_step()                                               # first run: compiles and allocates
        with wp.ScopedCapture(device=self.device) as capture:           # record one step as a CUDA graph
            self.cable_step()
        self.graph = capture.graph
        for _ in range(int(round(T_settle / self.dt))):
            wp.capture_launch(self.graph)
        for x, saved in keep:                                           # put the real velocities back
            wp.copy(x, saved)

        # segment velocities: straight line from the load end (x = 0) to the carrier end (x = 1)
        R, w, b = self.L.R.numpy(), self.L.omega.numpy(), self.L.b.numpy()
        v_a = self.L.v.numpy()[:, None, :] + np.einsum("exy,eiy->eix", R, np.cross(w[:, None, :], b[None, :, :]))
        v_c = self.v.numpy()
        self.C.va1.assign(v_a.astype(np.float32))
        self.C.vc1.assign(v_c)
        n_seg = self.C.n_seg
        x = np.clip((np.arange(n_seg + 2) - 0.5) / n_seg, 0.0, 1.0)[None, :, None]
        qd = self.states[0].body_qd.numpy().reshape(-1, n_seg + 2, 6)
        qd[:, :, :3] = (1.0 - x) * v_a.reshape(-1, 1, 3) + x * v_c.reshape(-1, 1, 3)
        self.states[0].body_qd.assign(qd.reshape(-1, 6))

    # Call once per step k, after carrier_step and load_step
    def step(self, k):
        wp.capture_launch(self.graph)
        wp.launch(correct_velocities, dim=self.dim[0], device=self.device,
                  inputs=[self.C, self.L, self.v, self.f_carrier, self.f_load_old, self.f_carrier_old,
                          self.v_hist, self.done, k, self.dt, self.m_carrier])
