import numpy as np
import warp as wp
import warnings
from sim.kernels import step
from sim.params import AEROSONDE_FRD, MomentCoeffs, ForceCoeffs, coeffs_from_dict

wp.init()


device = "cuda:0"
N_env = 1
n_air = 4
N = N_env * n_air
dt = 0.01
T_end = 10.0
n_steps = int(round(T_end / dt))
g = 9.81

m = 11.0
T_min = 0.0
T_max = 1.0e6

rho = 1.2682
eps = 1.0

I_B_np = np.array([[0.8244, 0.0,   0.1204],
                   [0.0,    1.135, 0.0   ],
                   [0.1204, 0.0,   1.759 ]])
I_B = wp.mat33(I_B_np.astype(np.float32))
I_B_inv = wp.mat33(np.linalg.inv(I_B_np).astype(np.float32))

moment_coeffs = coeffs_from_dict(MomentCoeffs, AEROSONDE_FRD)
force_coeffs = coeffs_from_dict(ForceCoeffs, AEROSONDE_FRD)
delta_max = wp.vec3(0.5, 0.5, 0.5)

p0_np = np.zeros((N, 3), dtype=np.float32)
p0_np[:, 2] = 1000.0

v0_np = np.zeros((N, 3), dtype=np.float32)
v0_np[:, 0] = np.linspace(10.0, 25.0, N)
v0_np[:, 2] = np.linspace(-5.0, 5.0, N)

def rot_y(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 0.0, s],
                     [0.0, 1.0, 0.0],
                     [-s, 0.0, c]])

theta_up = np.radians([90.0, 30.0, 0.0, 0.0])
R_np = np.stack([rot_y(-th) for th in theta_up]).astype(np.float32)

TEST = "B"   # "A": static R (omega0 = 0) with the Module 3 thrust cases. "B": rotation tests, T = 0.

if TEST == "A":
    T_np = np.array([m * g, 50.0, -50.0, 2.0e6], dtype=np.float32)
    omega0_np = np.zeros((N, 3), dtype=np.float32)
else:
    T_np = np.zeros(N, dtype=np.float32)
    omega0_np = np.array([[0.0, 2.0, 0.0],
                          [0.0, 0.5, 0.0],
                          [1.0, 0.5, -0.8],
                          [3.0, 1.0, 2.0]], dtype=np.float32)
    
f_ext_np = np.zeros((N, 3), dtype=np.float32)
w_np = np.zeros((N, 3), dtype=np.float32)
u_np = np.zeros((N, 3), dtype=np.float32)

p = wp.array(p0_np.reshape(N_env, n_air, 3), dtype=wp.vec3, device=device)
v = wp.array(v0_np.reshape(N_env, n_air, 3), dtype=wp.vec3, device=device)
omega = wp.array(omega0_np.reshape(N_env, n_air, 3), dtype=wp.vec3, device=device)

R = wp.array(R_np.reshape(N_env, n_air, 3, 3), dtype=wp.mat33, device=device)
T = wp.array(T_np.reshape(N_env, n_air), dtype=float, device=device)
f_ext = wp.array(f_ext_np.reshape(N_env, n_air, 3), dtype=wp.vec3, device=device)
w = wp.array(w_np.reshape(N_env, n_air, 3), dtype=wp.vec3, device=device)
low_airspeed = wp.zeros((N_env, n_air), dtype=int, device=device)
u = wp.array(u_np.reshape(N_env, n_air, 3), dtype=wp.vec3, device=device)

p_hist = wp.zeros((n_steps + 1, N_env, n_air), dtype=wp.vec3, device=device)
v_hist = wp.zeros((n_steps + 1, N_env, n_air), dtype=wp.vec3, device=device)
R_hist = wp.zeros((n_steps + 1, N_env, n_air), dtype=wp.mat33, device=device)
omega_hist = wp.zeros((n_steps + 1, N_env, n_air), dtype=wp.vec3, device=device)

wp.copy(p_hist[0], p)
wp.copy(v_hist[0], v)
wp.copy(R_hist[0], R)
wp.copy(omega_hist[0], omega)

for k in range(n_steps):
    wp.launch(
        step,
        dim=N_env,
        inputs=[p, v, R, omega, T, u, f_ext, w, p_hist, v_hist, R_hist, omega_hist, low_airspeed,
                k, dt, g, m, T_min, T_max, rho, eps, I_B, I_B_inv, moment_coeffs,force_coeffs, delta_max],
        device=device,
    )

wp.synchronize_device(device)

low_np = low_airspeed.numpy()
if low_np.any():
    warnings.warn(f"Airspeed dropped below eps = {eps} m/s for aircraft {np.argwhere(low_np).tolist()}")

# ============================================================
# VALIDATION (stage 1): not part of the simulator.
# A = exact solution, B = Euler in float64, C = Warp simulator.
# Moves to a test file once the module is structured.
# ============================================================

p_hist_np = p_hist.numpy().reshape(n_steps + 1, N, 3)
v_hist_np = v_hist.numpy().reshape(n_steps + 1, N, 3)

t = dt * np.arange(n_steps + 1)


p0 = p0_np.astype(np.float64)
v0 = v0_np.astype(np.float64)
e3 = np.array([0.0, 0.0, 1.0])

T_sat_np = np.clip(T_np.astype(np.float64), T_min, T_max)
nose = R_np[:, :, 0].astype(np.float64)
a = -g * e3 + (T_sat_np / m)[:, None] * nose + f_ext_np.astype(np.float64) / m

tt = t[:, None, None]

p_exact = p0[None] + v0[None] * tt + 0.5 * a[None] * tt**2
v_exact = v0[None] + a[None] * tt


p_euler = np.zeros((n_steps + 1, N, 3))
v_euler = np.zeros((n_steps + 1, N, 3))
p_euler[0] = p0
v_euler[0] = v0


for k in range(n_steps):
    v_euler[k + 1] = v_euler[k] + dt * a
    p_euler[k + 1] = p_euler[k] + dt * v_euler[k]


err_method = p_euler - p_exact
err_arith = p_hist_np - p_euler

predicted = -0.5 * dt * tt * a[None]

R_hist_np = R_hist.numpy().reshape(n_steps + 1, N, 3, 3)


print("B-A, max deviation from prediction [m]:", np.abs(err_method - predicted).max())
print("B-A velocity, max abs [m/s]:", np.abs(v_euler - v_exact).max())
print("C-B position, max abs per aircraft [m]:", np.abs(err_arith).max(axis=(0, 2)))
omega_hist_np = omega_hist.numpy().reshape(n_steps + 1, N, 3)

def exp_so3(phi):
    th = np.linalg.norm(phi)
    if th < 1e-12:
        return np.eye(3)
    K = np.array([[0.0, -phi[2], phi[1]], [phi[2], 0.0, -phi[0]], [-phi[1], phi[0], 0.0]]) / th
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * K @ K

for i in [0, 1]:
    R_exact = np.stack([R_np[i].astype(np.float64) @ exp_so3(tk * omega0_np[i].astype(np.float64)) for tk in t])
    print(f"aircraft {i}: max |R - R_exact| =", np.abs(R_hist_np[:, i] - R_exact).max(),
          " max |omega - omega0| =", np.abs(omega_hist_np[:, i] - omega0_np[i]).max())

RtR = np.swapaxes(R_hist_np, -1, -2) @ R_hist_np
print("max |R^T R - I| =", np.abs(RtR - np.eye(3)).max())