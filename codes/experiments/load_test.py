# Load alone, no cables (SIM_MODEL_NOTES.md §0.7): known forces at the 4 attachment points, known answers.
# 1: no force -> free fall. 2: four vertical forces m g / 4 -> stays at rest. 3: same, small tilt -> rocks like a
# pendulum (the attachment plane is h above the CoM), CoM at rest.
# Run from codes/: ../.venv/bin/python experiments/load_test.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import warp as wp
from sim.load import Load, load_step
from sim.params import LOAD_BOX, inertia_box

wp.init()
device = "cuda:0"
dt, g = 0.01, 9.81
m = LOAD_BOX["m"]
I_np = inertia_box(LOAD_BOX)
b_np = np.array(LOAD_BOX["attach"], dtype=np.float32)
h = b_np[0, 2]                        # height of the attachment plane above the CoM


def run(F_up, tilt, T_end):
    """One load at the origin, rolled by `tilt` about x, vertical force F_up at each attachment point."""
    n_steps = int(round(T_end / dt))
    c, s = np.cos(tilt), np.sin(tilt)
    R0 = np.array([[[1, 0, 0], [0, c, -s], [0, s, c]]], dtype=np.float32)
    f = np.tile(np.array([0.0, 0.0, F_up], dtype=np.float32), (1, len(b_np), 1))

    L = Load()
    L.p = wp.zeros(1, dtype=wp.vec3, device=device)
    L.v = wp.zeros(1, dtype=wp.vec3, device=device)
    L.omega = wp.zeros(1, dtype=wp.vec3, device=device)
    L.R = wp.array(R0, dtype=wp.mat33, device=device)
    L.f_cable = wp.array(f, dtype=wp.vec3, device=device)
    L.b = wp.array(b_np, dtype=wp.vec3, device=device)
    L.m = m
    L.I_B = wp.mat33(I_np.astype(np.float32))
    L.I_B_inv = wp.mat33(np.linalg.inv(I_np).astype(np.float32))
    L.p_hist = wp.zeros((n_steps + 1, 1), dtype=wp.vec3, device=device)
    L.v_hist = wp.zeros((n_steps + 1, 1), dtype=wp.vec3, device=device)
    L.R_hist = wp.zeros((n_steps + 1, 1), dtype=wp.mat33, device=device)
    L.omega_hist = wp.zeros((n_steps + 1, 1), dtype=wp.vec3, device=device)
    wp.copy(L.R_hist[0], L.R)
    done = wp.zeros(1, dtype=int, device=device)

    for k in range(n_steps):
        wp.launch(load_step, dim=1, inputs=[L, done, k, dt, g], device=device)
    return L.p_hist.numpy()[:, 0], L.R_hist.numpy()[:, 0]


p, _ = run(0.0, 0.0, 2.0)
print(f"1. free fall, 2 s:  z = {p[-1, 2]:.4f} m   (expected {-0.5 * g * 2.0**2:.4f})")

p, _ = run(m * g / 4, 0.0, 10.0)
print(f"2. at rest, 10 s:   max drift = {1000 * np.linalg.norm(p, axis=1).max():.3f} mm   (expected 0)")

tilt = np.radians(2.0)
p, R = run(m * g / 4, tilt, 20.0)
roll = np.arctan2(R[:, 2, 1], R[:, 1, 1])
i = np.where((roll[:-1] > 0) & (roll[1:] <= 0))[0]             # downward zero crossings, linearly interpolated
t_zero = (i + roll[i] / (roll[i] - roll[i + 1])) * dt
T_exact = 2 * np.pi * np.sqrt(I_np[0, 0] / (m * g * h)) * (1 + tilt**2 / 16)   # pendulum, first amplitude correction
print(f"3. tilt 2 deg:      period = {np.diff(t_zero).mean():.4f} s   (expected {T_exact:.4f})")
print(f"                    max CoM drift = {1000 * np.linalg.norm(p, axis=1).max():.3f} mm   (expected 0)")
