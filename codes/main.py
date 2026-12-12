import numpy as np
import warp as wp
import warnings
from sim.carrier_kernel import carrier_step
from sim.params import AEROSONDE_FRD, MomentCoeffs, ForceCoeffs, coeffs_from_dict, inertia_FLU, AIRCRAFT_PARTS
import matplotlib.pyplot as plt
from visualization import plotting
from visualization.replay import replay
from sim.collisions import build_collision_model, sync_poses_kernel, crash_kernel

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

# Start positions (x, y) at the corners of a 2 km box, all at 1000 m; the same in every environment
# (environments overlap in the replay, they never interact). The dynamics don't depend on p (constant rho, no ground).
box_corners = np.array([[0.0, 0.0], [0.0, 2000.0], [2000.0, 0.0], [2000.0, 2000.0]], dtype=np.float32)
assert n_air == 4, "start layout written for 4 aircraft per environment"
p0_np = np.zeros((N, 3), dtype=np.float32)
p0_np[:, :2] = np.tile(box_corners, (N_env, 1))
p0_np[:, 2] = 100.0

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

TEST = "C"   # "A": static R, Module 3 thrust. "B": rotation. "C": glide. "D": thrust levels. "E": banking (PROJECT_PLAN §7.1b).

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
elif TEST in ("E", "F"):
    # Near-level trim start (as test D, T = D), nose at trim alpha; inputs from t = 1 s (PROJECT_PLAN §7.1b).
    # E: aileron pulse 1-2 s: 0, +0.05, -0.05 (mirror of 1), +0.10 rad.
    # F: elevator step at 1 s, held: -0.05 (TE up), +0.05 (TE down); rudder pulse 1-2 s: +0.05, -0.05 (mirror).
    alpha_trim = np.radians(0.28)     # my trim estimate, PROJECT_PLAN §7.1b test C
    T_np = np.full(N, 18.4, dtype=np.float32)
    omega0_np = np.zeros((N, 3), dtype=np.float32)
    v0_np = np.zeros((N, 3), dtype=np.float32)
    v0_np[:, 0] = 34.4
    R_np = np.stack([rot_y(-alpha_trim)] * N).astype(np.float32)   # nose up by alpha_trim (as theta_up above)
    pulse_t = (1.0, 2.0)
    da_pulse = np.zeros(N, dtype=np.float32)
    de_step = np.zeros(N, dtype=np.float32)
    dr_pulse = np.zeros(N, dtype=np.float32)
    if TEST == "E":
        da_pulse = np.array([0.0, 0.05, -0.05, 0.10], dtype=np.float32)
    else:
        de_step = np.array([-0.05, 0.05, 0.0, 0.0], dtype=np.float32)
        dr_pulse = np.array([0.0, 0.0, 0.05, -0.05], dtype=np.float32)
else:
    T_np = np.zeros(N, dtype=np.float32)
    omega0_np = np.array([[0.0, 2.0, 0.0],
                          [0.0, 0.5, 0.0],
                          [1.0, 0.5, -0.8],
                          [3.0, 1.0, 2.0]], dtype=np.float32)

    
f_ext_np = np.zeros((N, 3), dtype=np.float32)
w_np = np.zeros((N, 3), dtype=np.float32)
u_np = np.zeros((N, 3), dtype=np.float32)

# Input schedules (host side, one row per step). Constant unless a test changes them below.
T_sched = np.tile(T_np, (n_steps, 1)).astype(np.float32)        # (n_steps, N)
u_sched = np.tile(u_np, (n_steps, 1, 1)).astype(np.float32)     # (n_steps, N, 3)

if TEST in ("E", "F"):
    k_on, k_off = int(round(pulse_t[0] / dt)), int(round(pulse_t[1] / dt))
    u_sched[k_on:k_off, :, 0] = da_pulse     # aileron pulse
    u_sched[k_on:, :, 1] = de_step           # elevator step, held to the end (k_on: = from k_on onwards)
    u_sched[k_on:k_off, :, 2] = dr_pulse     # rudder pulse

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

# Collision detection (SIM_MODEL_NOTES.md §0.4): near miss below d_warn (= Newton's detection gap), crash below d_crash
d_warn = 0.2
d_crash = 0.1
coll_model, coll_state, coll_pipe, contacts, body_of, env_of, air_of = build_collision_model(
    AIRCRAFT_PARTS, N_env, n_air, d_warn, device)
done = wp.zeros(N_env, dtype=int, device=device)                          # 1 = environment crashed (frozen)
env_crash_step = wp.full(N_env, -1, dtype=int, device=device)             # state index of the crash, -1 = none
crash_step = wp.full((N_env, n_air), -1, dtype=int, device=device)        # per aircraft
crash_reason = wp.zeros((N_env, n_air), dtype=int, device=device)         # 1 = ground, 2 = aircraft-aircraft
near_miss_hist = wp.full((n_steps + 1, N_env, n_air), float("inf"), dtype=float, device=device)

# One collision check of the current state (index k_state): sync poses -> Newton collide -> crash kernel
def check_collisions(k_state):
    wp.launch(sync_poses_kernel, dim=(N_env, n_air), inputs=[p, R, body_of, coll_state.body_q], device=device)
    coll_pipe.collide(coll_state, contacts)
    wp.launch(crash_kernel, dim=contacts.rigid_contact_max,
              inputs=[contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                      contacts.rigid_contact_point0, contacts.rigid_contact_point1, contacts.rigid_contact_normal,
                      contacts.rigid_contact_margin0, contacts.rigid_contact_margin1,
                      coll_model.shape_body, coll_state.body_q, env_of, air_of,
                      k_state, d_crash, d_warn, done, env_crash_step, crash_step, crash_reason, near_miss_hist],
              device=device)

check_collisions(0)   # initial state

wp.copy(p_hist[0], p)
wp.copy(v_hist[0], v)
wp.copy(R_hist[0], R)
wp.copy(omega_hist[0], omega)

for k in range(n_steps):
    # upload inputs only when they change
    if k == 0 or not np.array_equal(u_sched[k], u_sched[k - 1]):
        u.assign(u_sched[k].reshape(N_env, n_air, 3))
    if k == 0 or not np.array_equal(T_sched[k], T_sched[k - 1]):
        T.assign(T_sched[k].reshape(N_env, n_air))
    wp.launch(
        carrier_step,
        dim=N_env,
                inputs=[p, v, R, omega, T, u, f_ext, w, p_hist, v_hist, R_hist, omega_hist,
                acc_hist, omega_dot_hist, alpha_hist, beta_hist, V_a_hist, low_airspeed,done,
                k, dt, g, m, T_min, T_max, rho, eps, I_B, I_B_inv, moment_coeffs, force_coeffs, delta_max],
        device=device,
    )
    check_collisions(k + 1)   # contacts of the new state

wp.synchronize_device(device)

low_np = low_airspeed.numpy()
if low_np.any():
    warnings.warn(f"Airspeed dropped below eps = {eps} m/s for aircraft {np.argwhere(low_np).tolist()}")
    
# Collision summary (records reviewed after the run, §0.4)
cs, cr, nm = crash_step.numpy(), crash_reason.numpy(), near_miss_hist.numpy()
reasons = {1: "ground", 2: "aircraft-aircraft"}
for e, j in np.argwhere(cs >= 0):
    print(f"CRASH env {e} aircraft {j}: t = {cs[e, j] * dt:.2f} s, reason = {reasons.get(int(cr[e, j]), cr[e, j])}")
for e, j in np.argwhere(np.isfinite(nm).any(axis=0)):
    ks = np.where(np.isfinite(nm[:, e, j]))[0]
    print(f"near miss env {e} aircraft {j}: {len(ks)} steps, t = {ks[0] * dt:.2f}..{ks[-1] * dt:.2f} s, "
          f"min d = {nm[ks, e, j].min():.3f} m")
    
# ============================================================
# PLOTS (host side, one aircraft at a time): PROJECT_PLAN.md §7.1b
# ============================================================
plot_ids = [(0, 0), (0, 1)]   # (environment, aircraft) pairs to plot
replay_ids = []   # (environment, aircraft) pairs to replay in 3D; [] = no replay

t = dt * np.arange(n_steps + 1)  # state samples
t_d = t[:-1]                     # diagnostics and inputs (one per step)

for e_plot, j_plot in plot_ids:
    sel = lambda a: a.numpy()[:, e_plot, j_plot]
    p_h, v_h, R_h, om_h = sel(p_hist), sel(v_hist), sel(R_hist), sel(omega_hist)
    acc_h, omd_h = sel(acc_hist), sel(omega_dot_hist)
    alpha_h, beta_h, Va_h = sel(alpha_hist), sel(beta_hist), sel(V_a_hist)

    i_flat = e_plot * n_air + j_plot          # index into the flat host input arrays
    T_h = T_sched[:, i_flat]
    u_h = u_sched[:, i_flat]
    
    figs = [plotting.plot_translation(t, t_d, p_h, v_h, acc_h),
            plotting.plot_rotation(t, t_d, R_h, om_h, omd_h),
            plotting.plot_flight(t, t_d, v_h, alpha_h, beta_h, Va_h),
            plotting.plot_inputs(t_d, T_h, u_h),
            plotting.plot_energy(t, p_h, v_h, om_h, m, I_B_np, g),
            plotting.plot_trajectory_3d(p_h)]    
    
    k_c = int(env_crash_step.numpy()[e_plot])     # state index of this environment's crash, -1 = none
    if k_c >= 0:
        if cs[e_plot, j_plot] >= 0:               # this aircraft crashed
            label = f"CRASH ({reasons[int(cr[e_plot, j_plot])]})"
        else:                                     # another aircraft of the environment crashed: frozen with it
            label = f"env frozen: aircraft {np.where(cs[e_plot] >= 0)[0].tolist()} crashed"
        plotting.mark_crash(figs, k_c * dt, t[-1], label, p_h[k_c])

    
    for f in figs:
        f.suptitle(f"{f.get_suptitle()} | env {e_plot}, aircraft {j_plot}")

if replay_ids:
    replay(p_hist, R_hist, dt, replay_ids)

plt.show()