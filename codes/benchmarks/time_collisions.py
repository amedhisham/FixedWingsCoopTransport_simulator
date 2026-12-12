# Runtime of collision detection (SIM_MODEL_NOTES.md §0.4 point 6, PROJECT_PLAN §8.0 item 2d).
# Per step: A = carrier_step kernel only, B = step + check_collisions (sync -> Newton collide -> crash kernel).
# Setup copied from main.py (no tests, plots, replay). All aircraft in level trim flight at 1000 m, at the corners of
# a 2 km box: no crash, nothing close, so this measures the cost of CHECKING (broad phase every step, narrow phase
# almost never). Close formation will cost more; measure again then.
# Run from codes/:  PYTHONPATH=. ../.venv/bin/python benchmarks/time_collisions.py
import time
import numpy as np
import warp as wp
from sim.carrier_kernel import carrier_step
from sim.params import AEROSONDE_FRD, MomentCoeffs, ForceCoeffs, coeffs_from_dict, inertia_FLU, AIRCRAFT_PARTS
from sim.collisions import build_collision_model, sync_poses_kernel, crash_kernel

wp.config.quiet = True
wp.init()

device = "cuda:0"
n_air = 4
dt = 0.01
n_steps = 500          # timed steps (histories ~1.8 MB per step at 4096 environments; the GPU has 4 GB)
n_warmup = 20          # untimed steps first (first-launch allocation, caches)
N_env_list = [1, 64, 512, 4096]
g = 9.81
d_warn, d_crash = 0.2, 0.1

airframe = AEROSONDE_FRD
m = airframe["m"]
T_min, T_max = airframe["T_min"], airframe["T_max"]
delta_max = wp.vec3(airframe["da_max"], airframe["de_max"], airframe["dr_max"])
I_B_np = inertia_FLU(airframe)
I_B = wp.mat33(I_B_np.astype(np.float32))
I_B_inv = wp.mat33(np.linalg.inv(I_B_np).astype(np.float32))
moment_coeffs = coeffs_from_dict(MomentCoeffs, airframe)
force_coeffs = coeffs_from_dict(ForceCoeffs, airframe)
rho, eps = 1.2682, 1.0

def rot_y(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def setup(N_env):
    N = N_env * n_air
    S = {"N_env": N_env}
    box_corners = np.array([[0.0, 0.0], [0.0, 2000.0], [2000.0, 0.0], [2000.0, 2000.0]], dtype=np.float32)
    p0 = np.zeros((N, 3), dtype=np.float32)
    p0[:, :2] = np.tile(box_corners, (N_env, 1))
    p0[:, 2] = 1000.0
    v0 = np.zeros((N, 3), dtype=np.float32)
    v0[:, 0] = 34.4                                              # level trim (test D start)
    R0 = np.stack([rot_y(-np.radians(0.28))] * N).astype(np.float32)
    S["init"] = (p0, v0, R0)

    vec = lambda: wp.zeros((N_env, n_air), dtype=wp.vec3, device=device)
    S["p"], S["v"], S["omega"] = vec(), vec(), vec()
    S["R"] = wp.zeros((N_env, n_air), dtype=wp.mat33, device=device)
    S["T"] = wp.full((N_env, n_air), 18.4, dtype=float, device=device)
    S["u"], S["f_ext"], S["w"] = vec(), vec(), vec()
    S["low_airspeed"] = wp.zeros((N_env, n_air), dtype=int, device=device)

    H = n_warmup + n_steps
    S["p_hist"] = wp.zeros((H + 1, N_env, n_air), dtype=wp.vec3, device=device)
    S["v_hist"] = wp.zeros((H + 1, N_env, n_air), dtype=wp.vec3, device=device)
    S["R_hist"] = wp.zeros((H + 1, N_env, n_air), dtype=wp.mat33, device=device)
    S["omega_hist"] = wp.zeros((H + 1, N_env, n_air), dtype=wp.vec3, device=device)
    S["acc_hist"] = wp.zeros((H, N_env, n_air), dtype=wp.vec3, device=device)
    S["omega_dot_hist"] = wp.zeros((H, N_env, n_air), dtype=wp.vec3, device=device)
    S["alpha_hist"] = wp.zeros((H, N_env, n_air), dtype=float, device=device)
    S["beta_hist"] = wp.zeros((H, N_env, n_air), dtype=float, device=device)
    S["V_a_hist"] = wp.zeros((H, N_env, n_air), dtype=float, device=device)

    t0 = time.perf_counter()
    (S["coll_model"], S["coll_state"], S["coll_pipe"], S["contacts"],
     S["body_of"], S["env_of"], S["air_of"]) = build_collision_model(AIRCRAFT_PARTS, N_env, n_air, d_warn, device)
    wp.synchronize_device(device)
    S["t_build"] = time.perf_counter() - t0

    S["done"] = wp.zeros(N_env, dtype=int, device=device)
    S["env_crash_step"] = wp.full(N_env, -1, dtype=int, device=device)
    S["crash_step"] = wp.full((N_env, n_air), -1, dtype=int, device=device)
    S["crash_reason"] = wp.zeros((N_env, n_air), dtype=int, device=device)
    S["near_miss_hist"] = wp.full((H + 1, N_env, n_air), float("inf"), dtype=float, device=device)
    return S


def reset(S):
    N_env = S["N_env"]
    p0, v0, R0 = S["init"]
    S["p"].assign(p0.reshape(N_env, n_air, 3))
    S["v"].assign(v0.reshape(N_env, n_air, 3))
    S["R"].assign(R0.reshape(N_env, n_air, 3, 3))
    S["omega"].zero_()
    S["done"].zero_()
    S["env_crash_step"].fill_(-1)
    S["crash_step"].fill_(-1)
    S["near_miss_hist"].fill_(float("inf"))


def check_collisions(S, k_state):        # as in main.py
    c = S["contacts"]
    wp.launch(sync_poses_kernel, dim=(S["N_env"], n_air),
              inputs=[S["p"], S["R"], S["body_of"], S["coll_state"].body_q], device=device)
    S["coll_pipe"].collide(S["coll_state"], c)
    wp.launch(crash_kernel, dim=c.rigid_contact_max,
              inputs=[c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
                      c.rigid_contact_point0, c.rigid_contact_point1, c.rigid_contact_normal,
                      c.rigid_contact_margin0, c.rigid_contact_margin1,
                      S["coll_model"].shape_body, S["coll_state"].body_q, S["env_of"], S["air_of"],
                      k_state, d_crash, d_warn, S["done"], S["env_crash_step"], S["crash_step"],
                      S["crash_reason"], S["near_miss_hist"]],
              device=device)


def step_once(S, k):                      # as in main.py
    wp.launch(carrier_step, dim=S["N_env"],
              inputs=[S["p"], S["v"], S["R"], S["omega"], S["T"], S["u"], S["f_ext"], S["w"],
                      S["p_hist"], S["v_hist"], S["R_hist"], S["omega_hist"],
                      S["acc_hist"], S["omega_dot_hist"], S["alpha_hist"], S["beta_hist"], S["V_a_hist"],
                      S["low_airspeed"], S["done"],
                      k, dt, g, m, T_min, T_max, rho, eps, I_B, I_B_inv, moment_coeffs, force_coeffs, delta_max],
              device=device)


def run(S, with_collisions):
    reset(S)
    if with_collisions:
        check_collisions(S, 0)
    for k in range(n_warmup):
        step_once(S, k)
        if with_collisions:
            check_collisions(S, k + 1)
    wp.synchronize_device(device)
    t0 = time.perf_counter()
    for k in range(n_warmup, n_warmup + n_steps):
        step_once(S, k)
        if with_collisions:
            check_collisions(S, k + 1)
    wp.synchronize_device(device)
    return (time.perf_counter() - t0) / n_steps * 1e3      # ms per step


print(f"{n_steps} timed steps, {n_air} aircraft per environment, level flight far apart (no contacts)\n")
print(f"{'N_env':>6} {'total ac':>8} {'build [s]':>10} {'A step [ms]':>12} {'B +coll [ms]':>13} "
      f"{'B-A [ms]':>9} {'B/A':>6} {'max contacts':>13}")
for N_env in N_env_list:
    S = setup(N_env)
    t_A = run(S, False)
    t_B = run(S, True)
    crashed = int(S["done"].numpy().sum())
    print(f"{N_env:>6} {N_env * n_air:>8} {S['t_build']:>10.2f} {t_A:>12.3f} {t_B:>13.3f} "
          f"{t_B - t_A:>9.3f} {t_B / t_A:>6.1f} {S['contacts'].rigid_contact_max:>13}"
          + (f"   !! {crashed} env crashed" if crashed else ""))
    del S
    wp.synchronize_device(device)
