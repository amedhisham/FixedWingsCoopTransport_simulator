import numpy as np
import warp as wp
import warnings
from sim.carrier_kernel import carrier_step
from sim.params import AEROSONDE_FRD, MomentCoeffs, ForceCoeffs, coeffs_from_dict, inertia_FLU, AIRCRAFT_PARTS,LOAD_BOX, CABLE
import matplotlib.pyplot as plt
from visualization import plotting
from visualization.replay import replay
from sim.collisions import build_collision_model, sync_poses_kernel, sync_load_kernel, crash_kernel, sync_cables_kernel
from sim.load import make_load, load_step
from sim.cables import CableSim
from control.inverse_map import inverse_map, make_flyable
from control.coefficients import simulator_curves

wp.init()


device = "cuda:0"
N_env = 1
n_air = 4
N = N_env * n_air
dt = 0.002
T_end = 30.0
n_steps = int(round(T_end / dt))
g = 9.81

replay_ids = [(0, 0), (0, 1), (0, 2), (0, 3)]   # (environment, aircraft) pairs to replay in 3D; [] = no replay
replay_every = 10                                # one replay frame every 10 steps (0.1 s)

plot_ids = [(0, 0), (0, 1), (0, 2), (0, 3)]   # (environment, aircraft) pairs to plot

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

TEST = "H"   # "A": static R, Module 3 thrust. "B": rotation. "C": glide. "D": thrust levels. "E": banking (PROJECT_PLAN §7.1b).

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
elif TEST in ("G", "H"):
       # Load on 4 cables, no control: all fly along +x at the same speed, carriers on a cone (cable angle theta_c from
    # the vertical) around the load. Speed and thrust are my level-flight estimate for aircraft + load share (test D scaled).
    p_load0 = np.array([0.0, 0.0, 100.0])
    theta_c = np.radians(0.0)
    b_np = np.array(LOAD_BOX["attach"])
    out = b_np * [1.0, 1.0, 0.0]
    out /= np.linalg.norm(out, axis=1)[:, None]                          # horizontal, from the load centre to the corner
    T_cable = LOAD_BOX["m"] * g / (n_air * np.cos(theta_c))
    EA = CABLE["E"] * np.pi * (CABLE["d"] / 2) ** 2
    length = CABLE["L"] * (1.0 + T_cable / EA)                           # cable length under that tension
    carriers = p_load0 + b_np + length * (np.sin(theta_c) * out + np.cos(theta_c) * np.array([0.0, 0.0, 1.0]))
    p0_np = np.tile(carriers, (N_env, 1)).astype(np.float32)
    n_lift = 1.0 + LOAD_BOX["m"] / (n_air * m)                           # lift needed / aircraft weight
    v0_np = np.zeros((N, 3), dtype=np.float32)
    v0_np[:, 0] = 34.4 * np.sqrt(n_lift)
    T_np = np.full(N, 18.4 * n_lift, dtype=np.float32)
    omega0_np = np.zeros((N, 3), dtype=np.float32)
    R_np = np.stack([rot_y(-np.radians(0.28))] * N).astype(np.float32)   # nose at trim alpha, as test E       
elif TEST == "I":
    # Inverse map, open loop (PROJECT_PLAN §8.0 item 5b): level circles at V_c, one radius per aircraft, centred on
    # the start corners, no cable. The map gives T(t), u(t) and the start state; the simulator flies them unchanged.
    V_c = 25.0
    radii = [65.0, 80.0, 95.0, 110.0]
    t_map = dt * np.arange(n_steps)
    C_L, C_D = simulator_curves(airframe)
    delta_max_np = np.array([airframe["da_max"], airframe["de_max"], airframe["dr_max"]])
    T_map, u_map = np.zeros((n_steps, n_air)), np.zeros((n_steps, n_air, 3))
    centres = p0_np[:n_air].astype(np.float64)
    omega0_np = np.zeros((N, 3), dtype=np.float32)
    for j, r in enumerate(radii):
        w_c = V_c / r                                                    # turn rate, counter-clockwise (left turn)
        radial = np.stack([np.cos(w_c * t_map), np.sin(w_c * t_map), 0 * t_map], axis=1)
        tangent = np.stack([-np.sin(w_c * t_map), np.cos(w_c * t_map), 0 * t_map], axis=1)
        out = inverse_map(t_map, V_c * tangent, -V_c * w_c * radial, np.zeros_like(radial), airframe, rho, g, I_B_np,
                          C_L, C_D, -0.3, 0.41, report_path=f"inverse_map_report_ac{j}.txt")
        T_map[:, j], u_map[:, j] = make_flyable(out["T"], out["u"], T_min, T_max, delta_max_np)
        for e in range(N_env):                                           # same start in every environment
            i = e * n_air + j
            p0_np[i] = centres[j] + r * radial[0]
            v0_np[i] = V_c * tangent[0]
            R_np[i] = out["R"][0]
            omega0_np[i] = out["omega_B"][0]
    T_np = np.tile(T_map[0], N_env).astype(np.float32)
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
elif TEST == "H":
    T_sched[int(round(1.0 / dt)):] *= 2.0                                     # from 1 s: double thrust -> climb
    # u_sched[step, aircraft, surface]: surface 0 = aileron, 1 = elevator, 2 = rudder [rad]
    u_sched[int(round(10.0 / dt)):int(round(11.0 / dt)), :, 0] = 0.02           # 5-6 s: aileron pulse -> bank right
elif TEST == "I":
    T_sched[:] = np.tile(T_map, (1, N_env))                                    # same commands in every environment
    u_sched[:] = np.tile(u_map, (1, N_env, 1))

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

with_load = TEST in ("G", "H")
names = [f"aircraft {j}" for j in range(n_air)]                           # the objects, in table order
if with_load:
    names += ["load"] + [f"cable {i}" for i in range(n_air)]

n_obj = len(names)
coll_model, coll_state, coll_pipe, contacts, body_of, env_of, obj_of = build_collision_model(
    AIRCRAFT_PARTS, N_env, n_air, d_warn, device, load=LOAD_BOX if with_load else None,
    cable=CABLE if with_load else None)
done = wp.zeros(N_env, dtype=int, device=device)                          # 1 = environment crashed (frozen)
env_crash_step = wp.full(N_env, -1, dtype=int, device=device)             # state index of the crash, -1 = none
crash_step = wp.full((N_env, n_obj), -1, dtype=int, device=device)        # per object
crash_reason = wp.full((N_env, n_obj), -1, dtype=int, device=device)      # object it hit, -1 = ground
near_miss_hist = wp.full((n_steps + 1, N_env, n_obj), float("inf"), dtype=float, device=device)

# One collision check of the current state (index k_state): sync poses -> Newton collide -> crash kernel
def check_collisions(k_state):
    wp.launch(sync_poses_kernel, dim=(N_env, n_air), inputs=[p, R, body_of, coll_state.body_q], device=device)
    if with_load:
        wp.launch(sync_load_kernel, dim=N_env, inputs=[load, body_of, n_air, coll_state.body_q], device=device)
        wp.launch(sync_cables_kernel, dim=(N_env, n_air, CABLE["n_seg"]),
                  inputs=[cables.C, cables.states[0].body_q, body_of, n_air, coll_state.body_q], device=device)
        
    coll_pipe.collide(coll_state, contacts)
    wp.launch(crash_kernel, dim=contacts.rigid_contact_max,
              inputs=[contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                      contacts.rigid_contact_point0, contacts.rigid_contact_point1, contacts.rigid_contact_normal,
                      contacts.rigid_contact_margin0, contacts.rigid_contact_margin1,
                      coll_model.shape_body, coll_state.body_q, env_of, obj_of,
                      k_state, d_crash, d_warn, done, env_crash_step, crash_step, crash_reason, near_miss_hist],
              device=device)

load, cable_shapes = None, None
if with_load:
    load = make_load(LOAD_BOX, np.tile(p_load0, (N_env, 1)), v0_np.reshape(N_env, n_air, 3)[:, 0],
                     np.stack([np.eye(3)] * N_env), n_steps, device)
    cables = CableSim(CABLE, load, p, v, f_ext, v_hist, done, dt, g, m, device, substeps=2)
    cable_shapes = [cables.shape()]                                      # for the replay, every replay_every steps
    f_load_hist = wp.zeros((n_steps + 1, N_env, n_air), dtype=wp.vec3, device=device)
    f_carrier_hist = wp.zeros((n_steps + 1, N_env, n_air), dtype=wp.vec3, device=device)
    wp.copy(f_load_hist[0], load.f_cable)
    wp.copy(f_carrier_hist[0], f_ext)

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
    if with_load:
        wp.launch(load_step, dim=N_env, inputs=[load, done, k, dt, g], device=device)
        cables.step(k)
        wp.copy(f_load_hist[k + 1], load.f_cable)
        wp.copy(f_carrier_hist[k + 1], f_ext)
        if replay_ids and (k + 1) % replay_every == 0:
            cable_shapes.append(cables.shape())

    check_collisions(k + 1)   # contacts of the new state

wp.synchronize_device(device)

low_np = low_airspeed.numpy()
if low_np.any():
    warnings.warn(f"Airspeed dropped below eps = {eps} m/s for aircraft {np.argwhere(low_np).tolist()}")
    
# Collision summary (records reviewed after the run, §0.4)
cs, cr, nm = crash_step.numpy(), crash_reason.numpy(), near_miss_hist.numpy()
hit_name = lambda e, j: "ground" if cr[e, j] < 0 else names[cr[e, j]]
for e, j in np.argwhere(cs >= 0):
    print(f"CRASH env {e} {names[j]}: t = {cs[e, j] * dt:.2f} s, hit {hit_name(e, j)}")
for e, j in np.argwhere(np.isfinite(nm).any(axis=0)):
    ks = np.where(np.isfinite(nm[:, e, j]))[0]
    print(f"near miss env {e} {names[j]}: {len(ks)} steps, t = {ks[0] * dt:.2f}..{ks[-1] * dt:.2f} s, "
          f"min d = {nm[ks, e, j].min():.3f} m")
    
# ============================================================
# PLOTS (host side, one aircraft at a time): PROJECT_PLAN.md §7.1b
# ============================================================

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
            label = f"CRASH (hit {hit_name(e_plot, j_plot)})"
        else:                                     # another aircraft of the environment crashed: frozen with it
            label = f"env frozen: {', '.join(names[j] for j in np.where(cs[e_plot] >= 0)[0])} crashed"
        plotting.mark_crash(figs, k_c * dt, t[-1], label, p_h[k_c])

    
    for f in figs:
        f.suptitle(f"{f.get_suptitle()} | env {e_plot}, aircraft {j_plot}")

if with_load and plot_ids:
    e_plot = plot_ids[0][0]
    k_c = int(env_crash_step.numpy()[e_plot])
    T_load = np.linalg.norm(f_load_hist.numpy()[:, e_plot], axis=2)      # tension at the load end, (n_steps + 1, n_air)
    T_carrier = np.linalg.norm(f_carrier_hist.numpy()[:, e_plot], axis=2)
    if k_c >= 0:
        T_load[k_c + 1:] = T_carrier[k_c + 1:] = np.nan                  # no meaning after a crash (frozen environment)
    p_h = load.p_hist.numpy()[:, e_plot]
    fig = plotting.plot_load(t, p_h, load.v_hist.numpy()[:, e_plot], load.R_hist.numpy()[:, e_plot], T_load, T_carrier)
    if k_c >= 0:
        plotting.mark_crash([fig], k_c * dt, t[-1], "environment crashed", p_h[k_c])

if replay_ids:
    replay(p_hist, R_hist, dt, replay_ids, every=replay_every,
        load=load, cable_shapes=cable_shapes)

plt.show()