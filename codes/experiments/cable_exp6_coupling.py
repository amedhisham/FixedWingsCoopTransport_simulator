# Newton cable experiment 6: PROTOTYPE of the whole coupling loop (CABLE_SIMULATION_NOTES.md §12d and §13).
# A 10 kg load (sim/load.py, the real load_step) hangs from 4 cables (sim/cables.py, the real build_cables).
# Carriers: held fixed, or "free" = point masses of 11 kg held up by a constant force (no aero).
# Switches: correct = velocity correction (point 6); tau = damping time (point 7); damp_in = where the damping goes
# ("readout": added to lambda by us; "newton": Newton's own stretch_damping, lambda read alone).
# The kernels below are prototypes; the final versions go in sim/cables.py.
# Run from codes/:  ../.venv/bin/python experiments/cable_exp6_coupling.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import warp as wp
import newton
wp.config.quiet = True
from sim.load import Load, load_step
from sim.params import LOAD_BOX, CABLE, inertia_box
from sim.cables import build_cables

dev = "cuda:0"
dt, g, substeps, iters = 0.01, 9.81, 10, 20
m, m_c, n = LOAD_BOX["m"], 11.0, 4
I_np, b_np = inertia_box(LOAD_BOX), np.array(LOAD_BOX["attach"])
L_c, n_seg = CABLE["L"], CABLE["n_seg"]
EA = CABLE["E"] * np.pi * (CABLE["d"] / 2) ** 2
k_cable, k_joint = EA / L_c, (n_seg + 1) * EA / L_c
W = CABLE["rho"] * np.pi * (CABLE["d"] / 2) ** 2 * L_c * g            # weight of one cable


@wp.struct
class Cables:
    first_body: wp.array2d(dtype=int)
    first_joint: wp.array2d(dtype=int)
    n_seg: int
    l_hold: float
    c_joint: float
    o: wp.array2d(dtype=wp.vec3)
    a0: wp.array2d(dtype=wp.vec3)
    va0: wp.array2d(dtype=wp.vec3)
    a1: wp.array2d(dtype=wp.vec3)
    va1: wp.array2d(dtype=wp.vec3)
    c0: wp.array2d(dtype=wp.vec3)
    vc0: wp.array2d(dtype=wp.vec3)
    c1: wp.array2d(dtype=wp.vec3)
    vc1: wp.array2d(dtype=wp.vec3)

@wp.kernel
def update_ends(C: Cables, L: Load, p: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), body_q: wp.array(dtype=wp.transform), body_q_prev: wp.array(dtype=wp.transform)):
    e, i = wp.tid()
    C.a0[e, i] = C.a1[e, i]; C.va0[e, i] = C.va1[e, i]
    C.c0[e, i] = C.c1[e, i]; C.vc0[e, i] = C.vc1[e, i]
    C.a1[e, i] = L.p[e] + L.R[e] @ L.b[i]
    C.va1[e, i] = L.v[e] + L.R[e] @ wp.cross(L.omega[e], L.b[i])
    C.c1[e, i] = p[e, i]
    C.vc1[e, i] = v[e, i]
    shift = 0.5 * (C.a1[e, i] + C.c1[e, i]) - C.o[e, i]
    C.o[e, i] = C.o[e, i] + shift
    for s in range(C.n_seg + 2):
        b = C.first_body[e, i] + s
        body_q[b] = wp.transform(wp.transform_get_translation(body_q[b]) - shift, wp.transform_get_rotation(body_q[b]))
        body_q_prev[b] = wp.transform(wp.transform_get_translation(body_q_prev[b]) - shift, wp.transform_get_rotation(body_q_prev[b]))

@wp.func
def cubic_p(s: float, h: float, p0: wp.vec3, v0: wp.vec3, p1: wp.vec3, v1: wp.vec3):
    s2 = s * s; s3 = s2 * s
    return (2.0*s3 - 3.0*s2 + 1.0)*p0 + (s3 - 2.0*s2 + s)*h*v0 + (3.0*s2 - 2.0*s3)*p1 + (s3 - s2)*h*v1
@wp.func
def cubic_v(s: float, h: float, p0: wp.vec3, v0: wp.vec3, p1: wp.vec3, v1: wp.vec3):
    s2 = s * s
    return (6.0*s2 - 6.0*s)/h*(p0 - p1) + (3.0*s2 - 4.0*s + 1.0)*v0 + (3.0*s2 - 2.0*s)*v1

@wp.kernel
def move_holders(C: Cables, body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector), s: float, dt: float):
    e, i = wp.tid()
    half = wp.vec3(0.0, 0.0, 0.5 * C.l_hold); z3 = wp.vec3(0.0, 0.0, 0.0)
    o = C.o[e, i]
    b0 = C.first_body[e, i]; b1 = b0 + C.n_seg + 1
    xa = cubic_p(s, dt, C.a0[e, i] - o, C.va0[e, i], C.a1[e, i] - o, C.va1[e, i])
    xc = cubic_p(s, dt, C.c0[e, i] - o, C.vc0[e, i], C.c1[e, i] - o, C.vc1[e, i])
    body_q[b0] = wp.transform(xa - half, wp.transform_get_rotation(body_q[b0]))
    body_q[b1] = wp.transform(xc + half, wp.transform_get_rotation(body_q[b1]))
    body_qd[b0] = wp.spatial_vector(cubic_v(s, dt, C.a0[e, i] - o, C.va0[e, i], C.a1[e, i] - o, C.va1[e, i]), z3)
    body_qd[b1] = wp.spatial_vector(cubic_v(s, dt, C.c0[e, i] - o, C.vc0[e, i], C.c1[e, i] - o, C.vc1[e, i]), z3)

@wp.func
def anchor_velocity(X: wp.transform, qd: wp.spatial_vector, X_loc: wp.transform):
    r = wp.quat_rotate(wp.transform_get_rotation(X), wp.transform_get_translation(X_loc))
    return wp.spatial_top(qd) + wp.cross(wp.spatial_bottom(qd), r)
@wp.func
def joint_force(j: int, parent: int, lam: wp.array(dtype=wp.vec3), X_p: wp.array(dtype=wp.transform), X_c: wp.array(dtype=wp.transform), q: wp.array(dtype=wp.transform), qd: wp.array(dtype=wp.spatial_vector), c: float):
    rot = wp.transform_get_rotation(q[parent]) * wp.transform_get_rotation(X_p[j])
    dv = anchor_velocity(q[parent+1], qd[parent+1], X_c[j]) - anchor_velocity(q[parent], qd[parent], X_p[j])
    return wp.quat_rotate(rot, lam[j]) + c * dv
@wp.kernel
def read_forces(C: Cables, lam: wp.array(dtype=wp.vec3), X_p: wp.array(dtype=wp.transform), X_c: wp.array(dtype=wp.transform), q: wp.array(dtype=wp.transform), qd: wp.array(dtype=wp.spatial_vector), f_load: wp.array2d(dtype=wp.vec3), f_carrier: wp.array2d(dtype=wp.vec3)):
    e, i = wp.tid()
    j0 = C.first_joint[e, i]; b0 = C.first_body[e, i]
    f_load[e, i] = joint_force(j0, b0, lam, X_p, X_c, q, qd, C.c_joint)
    f_carrier[e, i] = -joint_force(j0 + C.n_seg, b0 + C.n_seg, lam, X_p, X_c, q, qd, C.c_joint)

# ---- velocity correction (point 6): v += dt/2 (f_new - f_old) / m ----------------------------------------------------
@wp.kernel
def correct_load(L: Load, f_old: wp.array2d(dtype=wp.vec3), k: int, dt: float):
    e = wp.tid()
    R_T = wp.transpose(L.R[e])
    dF = wp.vec3(0.0, 0.0, 0.0)
    dtau = wp.vec3(0.0, 0.0, 0.0)
    for i in range(L.b.shape[0]):
        df = L.f_cable[e, i] - f_old[e, i]
        dF += df
        dtau += wp.cross(L.b[i], R_T @ df)
    L.v[e] = L.v[e] + 0.5 * dt / L.m * dF
    L.omega[e] = L.omega[e] + 0.5 * dt * (L.I_B_inv @ dtau)
    L.v_hist[k + 1, e] = L.v[e]
    L.omega_hist[k + 1, e] = L.omega[e]


@wp.kernel
def refresh_load_end_velocity(C: Cables, L: Load):                    # corrected velocity = v_k of the next cubic path
    e, i = wp.tid()
    C.va1[e, i] = L.v[e] + L.R[e] @ wp.cross(L.omega[e], L.b[i])


@wp.kernel
def carrier_free(p: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), f: wp.array2d(dtype=wp.vec3),
                 support: float, mc: float, dt: float, g: float):
    e, i = wp.tid()
    a = wp.vec3(0.0, 0.0, support / mc - g) + f[e, i] / mc
    p[e, i] = p[e, i] + dt * v[e, i] + 0.5 * dt * dt * a
    v[e, i] = v[e, i] + dt * a


@wp.kernel
def correct_carrier(C: Cables, v: wp.array2d(dtype=wp.vec3), f: wp.array2d(dtype=wp.vec3),
                    f_old: wp.array2d(dtype=wp.vec3), mc: float, dt: float):
    e, i = wp.tid()
    v[e, i] = v[e, i] + 0.5 * dt / mc * (f[e, i] - f_old[e, i])
    C.vc1[e, i] = v[e, i]


def arr(x, t):
    return wp.array(np.asarray(x, dtype=np.int32 if t is int else np.float32), dtype=t, device=dev)


def zeros(shape, t):
    return wp.zeros(shape, dtype=t, device=dev)


def simulate(theta_deg, stretch, T_end, v0=(0, 0, 0), omega0=(0, 0, 0), correct=True, tau=0.0, damp_in="readout",
             free=False, T_settle=3.0):
    """theta: cable angle from the vertical; stretch: how much further than L the carriers are placed [m]."""
    v0, omega0 = np.array(v0, float), np.array(omega0, float)
    n_steps = int(round(T_end / dt))
    p_L = np.array([0.0, 0.0, 100.0])
    a = p_L + b_np
    radial = b_np * [1, 1, 0]
    radial = radial / np.linalg.norm(radial, axis=1)[:, None]
    th = np.radians(theta_deg)
    c = a + (np.sin(th) * radial + np.cos(th) * np.array([0, 0, 1.0])) * (L_c + stretch)

    model, o, first_body, first_joint = build_cables(CABLE, a, c, g, dev)
    if damp_in == "newton":                                           # same as add_rod(stretch_damping=...)
        kd, dof = model.joint_target_kd.numpy(), model.joint_qd_start.numpy()
        for j0 in first_joint:
            for j in range(j0, j0 + n_seg + 1):
                kd[dof[j]:dof[j] + 3] = tau * k_joint                 # 3 linear dofs: shear, shear, stretch
        model.joint_target_kd.assign(kd)
    solver = newton.solvers.SolverVBD(model, iterations=iters)
    s = [model.state(), model.state()]
    ctl = model.control()

    Ls = Load()
    Ls.p, Ls.v, Ls.R, Ls.omega = arr([p_L], wp.vec3), zeros(1, wp.vec3), arr([np.eye(3)], wp.mat33), zeros(1, wp.vec3)
    Ls.f_cable, Ls.b = zeros((1, n), wp.vec3), arr(b_np, wp.vec3)
    Ls.m = m
    Ls.I_B = wp.mat33(I_np.astype(np.float32))
    Ls.I_B_inv = wp.mat33(np.linalg.inv(I_np).astype(np.float32))
    Ls.p_hist, Ls.v_hist = zeros((n_steps + 1, 1), wp.vec3), zeros((n_steps + 1, 1), wp.vec3)
    Ls.R_hist, Ls.omega_hist = zeros((n_steps + 1, 1), wp.mat33), zeros((n_steps + 1, 1), wp.vec3)

    C = Cables()
    C.first_body, C.first_joint = arr([first_body], int), arr([first_joint], int)
    C.n_seg, C.l_hold = n_seg, CABLE["l_hold"]
    C.c_joint = tau * k_joint if damp_in == "readout" else 0.0
    C.o = arr([o], wp.vec3)
    C.a0, C.a1, C.c0, C.c1 = arr([a], wp.vec3), arr([a], wp.vec3), arr([c], wp.vec3), arr([c], wp.vec3)
    C.va0, C.va1, C.vc0, C.vc1 = (zeros((1, n), wp.vec3) for _ in range(4))
    p, v, f_carrier = arr([c], wp.vec3), zeros((1, n), wp.vec3), zeros((1, n), wp.vec3)
    done = zeros(1, int)
    f_old, fc_old = zeros((1, n), wp.vec3), zeros((1, n), wp.vec3)

    def cable_step():
        wp.launch(update_ends, (1, n), inputs=[C, Ls, p, v, s[0].body_q, solver.body_q_prev], device=dev)
        for i in range(substeps):
            A, B = s[i % 2], s[(i + 1) % 2]
            wp.launch(move_holders, (1, n), inputs=[C, A.body_q, A.body_qd, (i + 1) / substeps, dt], device=dev)
            A.clear_forces()
            solver.step(A, B, ctl, None, dt / substeps)
        wp.launch(read_forces, (1, n), inputs=[C, solver.joint_lambda_lin, model.joint_X_p, model.joint_X_c,
                                               s[0].body_q, s[0].body_qd, Ls.f_cable, f_carrier], device=dev)

    cable_step()                                                      # warm-up, then record the CUDA graph
    with wp.ScopedCapture(device=dev) as cap:
        cable_step()
    for _ in range(int(T_settle / dt)):                               # start-up: ends held, cables settle
        wp.capture_launch(cap.graph)
    f0, fc0 = Ls.f_cable.numpy()[0].copy(), f_carrier.numpy()[0].copy()

    if v0.any() or omega0.any():                                      # start-up: interpolated segment velocities
        va = v0 + np.cross(omega0, b_np)
        qd = s[0].body_qd.numpy()
        for i, fb in enumerate(first_body):
            for j in range(n_seg + 2):
                x = np.clip((j - 0.5) / n_seg, 0, 1)
                qd[fb + j, :3] = (1 - x) * va[i]
        s[0].body_qd.assign(qd)
        Ls.v.assign(v0[None].astype(np.float32)); Ls.omega.assign(omega0[None].astype(np.float32))
        C.va1.assign(va[None].astype(np.float32))

    support = m_c * g + m * g / n + W
    F, Fc = np.zeros((n_steps, n, 3)), np.zeros((n_steps, n, 3))
    for k in range(n_steps):
        wp.copy(f_old, Ls.f_cable); wp.copy(fc_old, f_carrier)
        if free:
            wp.launch(carrier_free, (1, n), inputs=[p, v, f_carrier, support, m_c, dt, g], device=dev)
        wp.launch(load_step, 1, inputs=[Ls, done, k, dt, g], device=dev)
        wp.capture_launch(cap.graph)
        if correct:
            wp.launch(correct_load, 1, inputs=[Ls, f_old, k, dt], device=dev)
            wp.launch(refresh_load_end_velocity, (1, n), inputs=[C, Ls], device=dev)
            if free:
                wp.launch(correct_carrier, (1, n), inputs=[C, v, f_carrier, fc_old, m_c, dt], device=dev)
        F[k], Fc[k] = Ls.f_cable.numpy()[0], f_carrier.numpy()[0]
    return dict(f0=f0, fc0=fc0, x=Ls.p_hist.numpy()[1:, 0] - p_L, R=Ls.R_hist.numpy()[1:, 0], F=F, Fc=Fc)


def swing_size(y, window):                                            # half of max - min, in successive windows
    w = int(round(window / dt))
    return np.array([np.ptp(y[i:i + w]) / 2 for i in range(0, len(y) - w + 1, w)])


def period(y):
    y = y - y.mean()
    i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    return np.diff(i - y[i] / (y[i + 1] - y[i]))[:10].mean() * dt


def decay_rate(y, T):                                                 # fit of exp(-rate t), down to 10 % of the start
    a = swing_size(y, T)
    t = np.arange(len(a)) * int(round(T / dt)) * dt
    ok = a > 0.1 * a[0]
    return -np.polyfit(t[ok], np.log(a[ok]), 1)[0]


np.set_printoptions(precision=2, suppress=True, linewidth=160)
tau = CABLE["tau"]
s_eq = (m * g / n + W / 2) * L_c / EA                                 # stretch at equilibrium
w_fix = np.sqrt(n * k_cable / m)                                      # bounce, carriers fixed
w_free = np.sqrt(k_cable * (n / m + 1 / m_c))                         # bounce, carriers free
w_rock = np.sqrt((n * k_cable * b_np[0, 1] ** 2 + m * g * 0.1) / I_np[0, 0])

print("1. at rest, vertical cables (expected 24.5 N on the load, 25.6 N on the carrier)")
r = simulate(0, s_eq, 10.0, tau=tau)
print("   first force f0 on the load:", *r["f0"], " on the carriers:", *r["fc0"])
print(f"   last 3 s, mean: load {r['F'][-300:].mean((0, 1))} N, carriers {r['Fc'][-300:].mean((0, 1))} N")

print(f"\n2. bounce, released ~4 cm too high, carriers fixed (expected period {2 * np.pi / w_fix:.3f} s)")
for label, kw in (("no correction, no damping", dict(correct=False)),
                  ("correction, no damping", dict()),
                  ("correction + damping in our readout", dict(tau=tau)),
                  ("correction + damping in Newton, lambda only", dict(tau=tau, damp_in="newton"))):
    r = simulate(0, 0.5 * s_eq, 10.0, **kw)
    z = r["x"][:, 2]
    print(f"   {label:<45} size every 2 s [cm]: {100 * swing_size(z, 2.0)}  period {period(z):.3f} s  "
          f"decay {decay_rate(z, 2 * np.pi / w_fix):+.3f} /s (expected from tau: {kw.get('tau', 0) * w_fix ** 2 / 2:.3f})")

print(f"\n3. bounce, carriers free (expected period {2 * np.pi / w_free:.3f} s): swing of the total cable force, every 2 s [N]")
for label, kw in (("no correction", dict(correct=False)), ("correction", dict()), ("correction + damping", dict(tau=tau))):
    r = simulate(0, 0.5 * s_eq, 10.0, free=True, **kw)
    T = r["F"][:, :, 2].sum(1)
    print(f"   {label:<45} {swing_size(T, 2.0)}  period {period(T):.3f} s")

print(f"\n4. load rocking about x (expected period {2 * np.pi / w_rock:.3f} s): size every 2 s [deg]")
for label, kw in (("no correction", dict(correct=False)), ("correction", dict()), ("correction + damping", dict(tau=tau))):
    r = simulate(0, s_eq, 10.0, omega0=(np.radians(1.0) * w_rock, 0, 0), **kw)
    roll = np.degrees(np.arctan2(r["R"][:, 2, 1], r["R"][:, 1, 1]))
    print(f"   {label:<45} {swing_size(roll, 2.0)}  period {period(roll):.3f} s")

print(f"\n5. sideways swing, 0.5 m/s (simple pendulum: period {2 * np.pi * np.sqrt((L_c + s_eq) / g):.2f} s)")
for label, kw in (("no correction", dict(correct=False)), ("correction", dict()), ("correction + damping", dict(tau=tau))):
    x = simulate(0, s_eq, 40.0, v0=(0.5, 0, 0), **kw)["x"][:, 0]
    print(f"   {label:<45} largest |x| every 10 s [m]: {np.array([abs(x[i:i + 1000]).max() for i in range(0, 4000, 1000)]).round(3)}"
          f"  period {period(x):.2f} s")

r = simulate(60, m * g / 2 * L_c / EA, 15.0, tau=tau)
print(f"\n6. cone, 60 deg (straight massless cable: 49.05 N): {np.linalg.norm(r['F'][-200:], axis=2).mean():.2f} N per cable, "
      f"sum on the load {r['F'][-200:].sum(1).mean(0)} N (weight {m * g:.1f}), sideways drift {abs(r['x'][:, :2]).max():.4f} m")
