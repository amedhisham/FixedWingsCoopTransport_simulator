# Test of the real coupling code: sim/load.py + sim/cables.py (CABLE_SIMULATION_NOTES.md §12d point 5, §13.14).
# A 10 kg load on 4 nylon-like cables. The carriers are simple here (no aero): "fixed", "constant velocity" or "free"
# (11 kg point masses held up by a constant force). Every case has a hand answer. Run from codes/:
#   ../.venv/bin/python experiments/cable_test.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import warp as wp
wp.config.quiet = True
from sim.load import Load, load_step
from sim.cables import CableSim
from sim.params import LOAD_BOX, CABLE, inertia_box

device, dt, g, n = "cuda:0", 0.01, 9.81, 4
m, m_c = LOAD_BOX["m"], 11.0
I_np, b_np = inertia_box(LOAD_BOX), np.array(LOAD_BOX["attach"])
L_c, A = CABLE["L"], np.pi * (CABLE["d"] / 2) ** 2
k_cable, W = CABLE["E"] * A / L_c, CABLE["rho"] * A * L_c * g            # cable stiffness [N/m], weight [N]


@wp.kernel
def simple_carrier(p: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3), f: wp.array2d(dtype=wp.vec3),
                   support: float, mc: float, dt: float, g: float, free: int):
    e, i = wp.tid()
    a = wp.vec3(0.0, 0.0, 0.0)
    if free == 1:
        a = wp.vec3(0.0, 0.0, support / mc - g) + f[e, i] / mc
    p[e, i] = p[e, i] + dt * v[e, i] + 0.5 * dt * dt * a
    v[e, i] = v[e, i] + dt * a


def run(T_end, theta=0.0, stretch=(0.0,), v0=(0, 0, 0), v_carrier=(0, 0, 0), omega0=(0, 0, 0), free=False, z0=100.0):
    """One environment per entry of `stretch` (carriers placed L + stretch away from the load corners)."""
    N, n_steps = len(stretch), int(round(T_end / dt))
    arr = lambda x, t: wp.array(np.asarray(x, dtype=np.float32), dtype=t, device=device)
    zer = lambda s, t: wp.zeros(s, dtype=t, device=device)
    p_L = np.array([0.0, 0.0, z0])
    radial = b_np * [1, 1, 0]
    radial = radial / np.linalg.norm(radial, axis=1)[:, None]
    along = np.sin(np.radians(theta)) * radial + np.cos(np.radians(theta)) * np.array([0, 0, 1.0])
    c = np.stack([p_L + b_np + along * (L_c + s) for s in stretch])

    L = Load()
    L.p, L.v = arr([p_L] * N, wp.vec3), arr([v0] * N, wp.vec3)
    L.R, L.omega = arr([np.eye(3)] * N, wp.mat33), arr([omega0] * N, wp.vec3)
    L.f_cable, L.b = zer((N, n), wp.vec3), arr(b_np, wp.vec3)
    L.m, L.I_B = m, wp.mat33(I_np.astype(np.float32))
    L.I_B_inv = wp.mat33(np.linalg.inv(I_np).astype(np.float32))
    L.p_hist, L.v_hist = zer((n_steps + 1, N), wp.vec3), zer((n_steps + 1, N), wp.vec3)
    L.R_hist, L.omega_hist = zer((n_steps + 1, N), wp.mat33), zer((n_steps + 1, N), wp.vec3)
    p, v, f_carrier = arr(c, wp.vec3), arr([[v_carrier] * n] * N, wp.vec3), zer((N, n), wp.vec3)
    v_hist, done = zer((n_steps + 1, N, n), wp.vec3), zer(N, int)

    cables = CableSim(CABLE, L, p, v, f_carrier, v_hist, done, dt, g, m_c if free else 1e12, device)
    f0 = L.f_cable.numpy(), f_carrier.numpy()
    F, Fc, c_h = (np.zeros((n_steps, N, n, 3)) for _ in range(3))
    for k in range(n_steps):
        wp.launch(simple_carrier, dim=(N, n), device=device,
                  inputs=[p, v, f_carrier, m_c * g + m * g / n + W, m_c, dt, g, int(free)])
        wp.launch(load_step, dim=N, inputs=[L, done, k, dt, g], device=device)
        cables.step(k)
        F[k], Fc[k], c_h[k] = L.f_cable.numpy(), f_carrier.numpy(), p.numpy()
    return dict(f0=f0, x=L.p_hist.numpy()[1:] - p_L, R=L.R_hist.numpy()[1:], F=F, Fc=Fc, c=c_h - p_L)


def size(y, window):                                                     # half of max - min in successive windows
    w = int(round(window / dt))
    return np.array([np.ptp(y[i:i + w]) / 2 for i in range(0, len(y) - w + 1, w)])


def period(y):
    y = y - y.mean()
    i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    return np.diff(i - y[i] / (y[i + 1] - y[i]))[:10].mean() * dt


def decay(y, T):
    a = size(y, T)
    ok = a > 0.1 * a[0]
    return -np.polyfit(np.arange(len(a))[ok] * int(round(T / dt)) * dt, np.log(a[ok]), 1)[0]


s_eq = (m * g / n + W / 2) / k_cable                                     # stretch at rest
w_fix = np.sqrt(n * k_cable / m)
w_free = np.sqrt(k_cable * (n / m + 1 / m_c))
w_rock = np.sqrt((n * k_cable * b_np[0, 1] ** 2 + m * g * 0.1) / I_np[0, 0])
np.set_printoptions(precision=3, suppress=True)

r = run(10.0, stretch=(s_eq, 0.5 * s_eq))                                # env 0 at rest, env 1 bouncing: independent?
print(f"1. at rest       load end  {r['F'][-300:, 0, :, 2].mean():7.3f} N  (expected {m * g / n:.3f})")
print(f"                 carrier   {r['Fc'][-300:, 0, :, 2].mean():7.3f} N  (expected {-(m * g / n + W):.3f})")
print(f"                 first force f0 {r['f0'][0][0, 0]} / {r['f0'][1][0, 0]}, load moved "
      f"{1000 * np.linalg.norm(r['x'][:, 0], axis=1).max():.1f} mm in 10 s (other environment bouncing)")
z = r["x"][:, 1, 2]
print(f"2. bounce        period {period(z):.3f} s  (expected {2 * np.pi / w_fix:.3f}), decay {decay(z, 2 * np.pi / w_fix):.3f} /s  "
      f"(expected {CABLE['tau'] * w_fix ** 2 / 2:.3f} + ~0.004 solver), size every 2 s [cm] {100 * size(z, 2.0)}")
T = run(10.0, stretch=(0.5 * s_eq,), free=True)["F"][:, 0, :, 2].sum(1)
print(f"3. free carriers period {period(T):.3f} s  (expected {2 * np.pi / w_free:.3f}), decay {decay(T, 2 * np.pi / w_free):.3f} /s  "
      f"(expected {CABLE['tau'] * w_free ** 2 / 2:.3f} + ~0.004)")
R = run(5.0, stretch=(s_eq,), omega0=(np.radians(1.0) * w_rock, 0, 0))["R"][:, 0]
roll = np.degrees(np.arctan2(R[:, 2, 1], R[:, 1, 1]))
print(f"4. rocking       period {period(roll[:200]):.3f} s  (expected {2 * np.pi / w_rock:.3f}), size every 1 s [deg] {size(roll, 1.0)}")
x = run(40.0, stretch=(s_eq,), v0=(0.5, 0, 0))["x"][:, 0, 0]
print(f"5. side swing    period {period(x):.2f} s  (expected ~{2 * np.pi * np.sqrt((L_c + s_eq) / g):.2f}, simple pendulum)")
r = run(10.0, theta=60.0, stretch=(m * g / 2 / k_cable,))
print(f"6. cone 60 deg   vertical sum {r['F'][-200:, 0, :, 2].sum(1).mean():.2f} N  (expected {m * g:.2f}), "
      f"sideways drift {1000 * np.abs(r['x'][:, 0, :2]).max():.2f} mm")
V = np.array([22.0, 10.0, 6.0])                                          # everything flies together at ~25 m/s
r = run(20.0, stretch=(s_eq,), v0=V, v_carrier=V, z0=1000.0)
mid = r["c"][:, 0].mean(1)                                               # middle of the 4 carriers
rel = r["x"][:, 0] - mid - (r["x"][0, 0] - mid[0])                       # load relative to the carriers
off = mid - mid[0] - V * dt * np.arange(len(mid))[:, None]               # carriers vs the ideal straight path
print(f"7. flying 500 m  load end  {r['F'][:, 0, :, 2].mean():7.3f} N  (expected {m * g / n:.3f}), rms noise "
      f"{r['F'][:, 0].std(axis=0).max():.3f} N, load moved relative to the carriers: max "
      f"{1000 * np.linalg.norm(rel, axis=1).max():.1f} mm (carriers themselves off the ideal path by "
      f"{1000 * np.linalg.norm(off, axis=1).max():.0f} mm: float32 position steps)")
