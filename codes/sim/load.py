import warp as wp
from .rotational import rotational_dynamics, so3_exp, phi_dot, orthonormalise
import numpy as np
from .params import inertia_box

# Load right-hand side (SIM_MODEL_NOTES.md §0.7): cable forces f_cable[e, i] (world) at b_load[i] (load body frame).
@wp.func
def load_derivatives(e: int, v: wp.vec3, R: wp.mat33, omega: wp.vec3,
                     f_cable: wp.array2d(dtype=wp.vec3), b_load: wp.array(dtype=wp.vec3),
                     g: float, m: float, I_B: wp.mat33, I_B_inv: wp.mat33):
    R_T = wp.transpose(R)
    F_W = wp.vec3(0.0, 0.0, 0.0)
    tau_B = wp.vec3(0.0, 0.0, 0.0)
    for i in range(b_load.shape[0]):
        f_i = f_cable[e, i]
        F_W += f_i                                      # sum of forces, world
        tau_B += wp.cross(b_load[i], R_T @ f_i)         # sum of torques, body
    v_dot = wp.vec3(0.0, 0.0, -g) + F_W / m
    zero3 = wp.vec3(0.0, 0.0, 0.0)
    omega_dot = rotational_dynamics(omega, zero3, zero3, tau_B, I_B, I_B_inv)
    return v, v_dot, omega_dot                          # p_dot = v

# Everything the load kernel needs, one value per environment (b: one per cable)
@wp.struct
class Load:
    p: wp.array(dtype=wp.vec3)
    v: wp.array(dtype=wp.vec3)
    R: wp.array(dtype=wp.mat33)
    omega: wp.array(dtype=wp.vec3)
    f_cable: wp.array2d(dtype=wp.vec3)       # (N_env, n_air), world
    b: wp.array(dtype=wp.vec3)               # (n_air,), load body frame
    m: float
    I_B: wp.mat33
    I_B_inv: wp.mat33
    p_hist: wp.array2d(dtype=wp.vec3)        # (n_steps + 1, N_env)
    v_hist: wp.array2d(dtype=wp.vec3)
    R_hist: wp.array2d(dtype=wp.mat33)
    omega_hist: wp.array2d(dtype=wp.vec3)


# One RK4 step of the load, same scheme as the aircraft (SIM_MODEL_NOTES.md §2.6, §0.7). One thread per environment.
@wp.kernel
def load_step(L: Load, done: wp.array(dtype=int), k: int, dt: float, g: float):
    e = wp.tid()

    # frozen environment (§0.4): pose kept, velocities NaN
    if done[e] == 1:
        nan3 = wp.vec3(wp.nan, wp.nan, wp.nan)
        L.p_hist[k + 1, e] = L.p[e]
        L.R_hist[k + 1, e] = L.R[e]
        L.v_hist[k + 1, e] = nan3
        L.omega_hist[k + 1, e] = nan3
        return

    p_k = L.p[e]
    v_k = L.v[e]
    R_k = L.R[e]
    omega_k = L.omega[e]

    # stage 1
    p_dot1, v_dot1, omega_dot1 = load_derivatives(e, v_k, R_k, omega_k,
                                                  L.f_cable, L.b, g, L.m, L.I_B, L.I_B_inv)
    phi_dot1 = omega_k

    # stage 2: half step with the stage-1 slopes
    phi2 = 0.5 * dt * phi_dot1
    omega2 = omega_k + 0.5 * dt * omega_dot1
    p_dot2, v_dot2, omega_dot2 = load_derivatives(e, v_k + 0.5 * dt * v_dot1, R_k @ so3_exp(phi2), omega2,
                                                  L.f_cable, L.b, g, L.m, L.I_B, L.I_B_inv)
    phi_dot2 = phi_dot(phi2, omega2)

    # stage 3: half step with the stage-2 slopes
    phi3 = 0.5 * dt * phi_dot2
    omega3 = omega_k + 0.5 * dt * omega_dot2
    p_dot3, v_dot3, omega_dot3 = load_derivatives(e, v_k + 0.5 * dt * v_dot2, R_k @ so3_exp(phi3), omega3,
                                                  L.f_cable, L.b, g, L.m, L.I_B, L.I_B_inv)
    phi_dot3 = phi_dot(phi3, omega3)

    # stage 4: full step with the stage-3 slopes
    phi4 = dt * phi_dot3
    omega4 = omega_k + dt * omega_dot3
    p_dot4, v_dot4, omega_dot4 = load_derivatives(e, v_k + dt * v_dot3, R_k @ so3_exp(phi4), omega4,
                                                  L.f_cable, L.b, g, L.m, L.I_B, L.I_B_inv)
    phi_dot4 = phi_dot(phi4, omega4)

    # weighted averages, one update per state
    p_next = p_k + (dt / 6.0) * (p_dot1 + 2.0 * p_dot2 + 2.0 * p_dot3 + p_dot4)
    v_next = v_k + (dt / 6.0) * (v_dot1 + 2.0 * v_dot2 + 2.0 * v_dot3 + v_dot4)
    omega_next = omega_k + (dt / 6.0) * (omega_dot1 + 2.0 * omega_dot2 + 2.0 * omega_dot3 + omega_dot4)
    phi_next = (dt / 6.0) * (phi_dot1 + 2.0 * phi_dot2 + 2.0 * phi_dot3 + phi_dot4)
    R_next = orthonormalise(R_k @ so3_exp(phi_next))

    L.p[e] = p_next
    L.v[e] = v_next
    L.R[e] = R_next
    L.omega[e] = omega_next
    L.p_hist[k + 1, e] = p_next
    L.v_hist[k + 1, e] = v_next
    L.R_hist[k + 1, e] = R_next
    L.omega_hist[k + 1, e] = omega_next

# Fill a Load from its data (LOAD_BOX) and start state. p0, v0: (N_env, 3), R0: (N_env, 3, 3), world; starts without spin.
def make_load(load, p0, v0, R0, n_steps, device):
    N_env = len(p0)
    I_np = inertia_box(load)
    L = Load()
    L.p = wp.array(np.asarray(p0, dtype=np.float32), dtype=wp.vec3, device=device)
    L.v = wp.array(np.asarray(v0, dtype=np.float32), dtype=wp.vec3, device=device)
    L.R = wp.array(np.asarray(R0, dtype=np.float32), dtype=wp.mat33, device=device)
    L.omega = wp.zeros(N_env, dtype=wp.vec3, device=device)
    L.b = wp.array(np.array(load["attach"], dtype=np.float32), dtype=wp.vec3, device=device)
    L.f_cable = wp.zeros((N_env, len(load["attach"])), dtype=wp.vec3, device=device)
    L.m = load["m"]
    L.I_B = wp.mat33(I_np.astype(np.float32))
    L.I_B_inv = wp.mat33(np.linalg.inv(I_np).astype(np.float32))
    L.p_hist = wp.zeros((n_steps + 1, N_env), dtype=wp.vec3, device=device)
    L.v_hist = wp.zeros((n_steps + 1, N_env), dtype=wp.vec3, device=device)
    L.R_hist = wp.zeros((n_steps + 1, N_env), dtype=wp.mat33, device=device)
    L.omega_hist = wp.zeros((n_steps + 1, N_env), dtype=wp.vec3, device=device)
    wp.copy(L.p_hist[0], L.p)
    wp.copy(L.v_hist[0], L.v)
    wp.copy(L.R_hist[0], L.R)
    return L