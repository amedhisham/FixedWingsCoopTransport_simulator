import numpy as np
import warp as wp
import warnings
from sim.kernels import step
from sim.params import AEROSONDE_FRD, MomentCoeffs, ForceCoeffs, coeffs_from_dict, inertia_FLU
import matplotlib.pyplot as plt
import plotting

wp.init()


device = "cuda:0"
N_env = 1
n_air = 4
N = N_env * n_air
dt = 0.01
T_end = 60.0
n_steps = int(round(T_end / dt))
g = 9.81

# Airframe: every aircraft parameter comes from this one dict (PROJECT_PLAN §7.1). Swap it to change airframe.
airframe = AEROSONDE_FRD

m = airframe["m"]
T_min = airframe["T_min"]
T_max = airframe["T_max"]
delta_max = wp.vec3(airframe["da_max"], airframe["de_max"], airframe["dr_max"])

I_B_np = inertia_FLU(airframe)
I_B = wp.mat33(I_B_np.astype(np.float32))
I_B_inv = wp.mat33(np.linalg.inv(I_B_np).astype(np.float32))

moment_coeffs = coeffs_from_dict(MomentCoeffs, airframe)
force_coeffs = coeffs_from_dict(ForceCoeffs, airframe)

# Environment and numerics (not aircraft parameters, stay outside the dict)
rho = 1.2682
eps = 1.0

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

TEST = "D"   # "A": static R, Module 3 thrust cases. "B": rotation tests, T = 0. "C": glide (PROJECT_PLAN §7.1b).

if TEST == "A":
    T_np = np.array([m * g, 50.0, -50.0, 2.0e6], dtype=np.float32)
    omega0_np = np.zeros((N, 3), dtype=np.float32)
elif TEST == "C":
    # Glide: T = 0, delta = 0, wings level, nose along +x, no rotation; start speeds 20..40 m/s.
    # A correct model settles every aircraft into the same steady glide, whatever the start speed.
    T_np = np.zeros(N, dtype=np.float32)
    omega0_np = np.zeros((N, 3), dtype=np.float32)
    v0_np = np.zeros((N, 3), dtype=np.float32)
    v0_np[:, 0] = np.linspace(20.0, 40.0, N)
    R_np = np.stack([np.eye(3)] * N).astype(np.float32)
elif TEST == "D":
    # Thrust: same as the glide but level start at the glide speed, T = 0, D/2, D, 2D (D = drag in the steady glide,
    # my trim estimate). Expect the same airspeed for all, and gamma from -10 deg (T = 0) to +10 deg (T = 2D).
    D_glide = 18.4
    T_np = np.array([0.0, 0.5, 1.0, 2.0], dtype=np.float32) * D_glide
    omega0_np = np.zeros((N, 3), dtype=np.float32)
    v0_np = np.zeros((N, 3), dtype=np.float32)
    v0_np[:, 0] = 34.4
    R_np = np.stack([np.eye(3)] * N).astype(np.float32)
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
acc_hist = wp.zeros((n_steps, N_env, n_air), dtype=wp.vec3, device=device)
omega_dot_hist = wp.zeros((n_steps, N_env, n_air), dtype=wp.vec3, device=device)
alpha_hist = wp.zeros((n_steps, N_env, n_air), dtype=float, device=device)
beta_hist = wp.zeros((n_steps, N_env, n_air), dtype=float, device=device)
V_a_hist = wp.zeros((n_steps, N_env, n_air), dtype=float, device=device)


wp.copy(p_hist[0], p)
wp.copy(v_hist[0], v)
wp.copy(R_hist[0], R)
wp.copy(omega_hist[0], omega)

for k in range(n_steps):
    wp.launch(
        step,
        dim=N_env,
                inputs=[p, v, R, omega, T, u, f_ext, w, p_hist, v_hist, R_hist, omega_hist,
                acc_hist, omega_dot_hist, alpha_hist, beta_hist, V_a_hist, low_airspeed,
                k, dt, g, m, T_min, T_max, rho, eps, I_B, I_B_inv, moment_coeffs, force_coeffs, delta_max],
        device=device,
    )

wp.synchronize_device(device)

low_np = low_airspeed.numpy()
if low_np.any():
    warnings.warn(f"Airspeed dropped below eps = {eps} m/s for aircraft {np.argwhere(low_np).tolist()}")

# No ground in the sim yet (PROJECT_PLAN §8.0 item 2b): warn if any aircraft went below z = 0.
z_min = p_hist.numpy()[..., 2].min(axis=0)   # lowest altitude per (env, aircraft) over the run
below = np.argwhere(z_min < 0.0)
if below.size:
    warnings.warn(f"No ground in the sim: aircraft {below.tolist()} went below z = 0 "
                  f"(lowest z = {z_min.min():.1f} m). Results after that point are meaningless.")

# ============================================================
# PLOTS (host side, one aircraft at a time): PROJECT_PLAN.md §7.1b
# ============================================================
plot_ids = [(0, 0), (0, 1), (0, 2), (0, 3)]   # (environment, aircraft) pairs to plot

t = dt * np.arange(n_steps + 1)  # state samples
t_d = t[:-1]                     # diagnostics and inputs (one per step)

for e_plot, j_plot in plot_ids:
    sel = lambda a: a.numpy()[:, e_plot, j_plot]
    p_h, v_h, R_h, om_h = sel(p_hist), sel(v_hist), sel(R_hist), sel(omega_hist)
    acc_h, omd_h = sel(acc_hist), sel(omega_dot_hist)
    alpha_h, beta_h, Va_h = sel(alpha_hist), sel(beta_hist), sel(V_a_hist)

    i_flat = e_plot * n_air + j_plot          # index into the flat host input arrays
    T_h = np.full(n_steps, T_np[i_flat])      # inputs are constant for now
    u_h = np.tile(u_np[i_flat], (n_steps, 1))

    figs = [plotting.plot_translation(t, t_d, p_h, v_h, acc_h),
            plotting.plot_rotation(t, t_d, R_h, om_h, omd_h),
            plotting.plot_flight(t, t_d, v_h, alpha_h, beta_h, Va_h),
            plotting.plot_inputs(t_d, T_h, u_h),
            plotting.plot_energy(t, p_h, v_h, om_h, m, I_B_np, g),
            plotting.plot_trajectory_3d(p_h)]
    for f in figs:
        f.suptitle(f"{f.get_suptitle()} | env {e_plot}, aircraft {j_plot}")

plt.show()