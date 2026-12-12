import warp as wp
from .air_data import air_data
from .translational import aero_force, translational_dynamics
from .rotational import aero_torque, rotational_dynamics, so3_exp,phi_dot, orthonormalise
from .params import MomentCoeffs, ForceCoeffs

# Right-hand side of the full aircraft ODE at one state (p, v, R, omega): SIM_MODEL_NOTES.md §0.1, §2.6.
# Air data -> aero torque and force -> eq. 3 (omega_dot) and Module 3 (p_dot, v_dot).
# Inputs held constant over the step: T, u_sat, f_ext, wind. Also returns V_a (low-airspeed flag).
@wp.func
def derivatives(v: wp.vec3, R: wp.mat33, omega: wp.vec3,
                T: float, u_sat: wp.vec3, f_ext: wp.vec3, wind: wp.vec3,
                g: float, m: float, T_min: float, T_max: float, rho: float, eps: float,
                I_B: wp.mat33, I_B_inv: wp.mat33,
                moment_coeffs: MomentCoeffs, force_coeffs: ForceCoeffs):
    V_a, e_a_B, alpha, beta, q = air_data(v, wind, R, rho, eps)
    tau_aero_B = aero_torque(alpha, beta, V_a, q, omega, u_sat, moment_coeffs, eps)
    F_aero_B = aero_force(alpha, beta, V_a, q, omega, u_sat, force_coeffs, eps)
    zero3 = wp.vec3(0.0, 0.0, 0.0)
    p_dot, v_dot = translational_dynamics(v, R, T, F_aero_B, f_ext, g, m, T_min, T_max)
    omega_dot = rotational_dynamics(omega, tau_aero_B, zero3, zero3, I_B, I_B_inv)
    return p_dot, v_dot, omega_dot, V_a

@wp.kernel
def carrier_step(
    p: wp.array2d(dtype=wp.vec3),
    v: wp.array2d(dtype=wp.vec3),
    R: wp.array2d(dtype=wp.mat33),
    omega: wp.array2d(dtype=wp.vec3),
    T: wp.array2d(dtype=float),
    u: wp.array2d(dtype=wp.vec3),
    f_ext: wp.array2d(dtype=wp.vec3),
    w: wp.array2d(dtype=wp.vec3),
    p_hist: wp.array3d(dtype=wp.vec3),
    v_hist: wp.array3d(dtype=wp.vec3),
    R_hist: wp.array3d(dtype=wp.mat33),
    omega_hist: wp.array3d(dtype=wp.vec3),
    acc_hist: wp.array3d(dtype=wp.vec3),
    omega_dot_hist: wp.array3d(dtype=wp.vec3),
    alpha_hist: wp.array3d(dtype=float),
    beta_hist: wp.array3d(dtype=float),
    V_a_hist: wp.array3d(dtype=float),
    low_airspeed: wp.array2d(dtype=int),
    done: wp.array(dtype=int),
    k: int,
    dt: float,
    g: float,
    m: float,
    T_min: float,
    T_max: float,
    rho: float,
    eps: float,
    I_B: wp.mat33,
    I_B_inv: wp.mat33,
    moment_coeffs: MomentCoeffs,
    force_coeffs: ForceCoeffs,
    delta_max: wp.vec3,
):
    e = wp.tid()
    n = p.shape[1]

    # frozen environment (crashed, SIM_MODEL_NOTES.md §0.4): no integration. In the histories, the pose (p, R) stays
    # frozen (the wreck stays visible where it crashed); v, omega and the diagnostics are NaN (not defined after a
    # crash), so plots stop at the crash. Crash time and reason are recorded separately (crash kernel).
    if done[e] == 1:
        nan3 = wp.vec3(wp.nan, wp.nan, wp.nan)
        for j in range(n):
            p_hist[k + 1, e, j] = p[e, j]
            R_hist[k + 1, e, j] = R[e, j]
            v_hist[k + 1, e, j] = nan3
            omega_hist[k + 1, e, j] = nan3
            acc_hist[k, e, j] = nan3
            omega_dot_hist[k, e, j] = nan3
            alpha_hist[k, e, j] = wp.nan
            beta_hist[k, e, j] = wp.nan
            V_a_hist[k, e, j] = wp.nan
        return

    for j in range(n):
        
        p_k = p[e, j]
        v_k = v[e, j]
        R_k = R[e, j]
        omega_k = omega[e, j]

        # inputs held constant over the step (§2.6 flags)
        u_k = u[e, j]
        u_sat = wp.vec3(wp.clamp(u_k[0], -delta_max[0], delta_max[0]),
                        wp.clamp(u_k[1], -delta_max[1], delta_max[1]),
                        wp.clamp(u_k[2], -delta_max[2], delta_max[2]))
        T_k = T[e, j]
        f_k = f_ext[e, j]
        w_k = w[e, j]

        # RK4 on (p, v, omega), RK4 on phi for R: SIM_MODEL_NOTES.md §2.6
        # stage 1: phi_1 = 0, R_1 = R_k, phi_dot_1 = omega_k (J_r(0) = I)
        p_dot1, v_dot1, omega_dot1, V_a1 = derivatives(v_k, R_k, omega_k, T_k, u_sat, f_k, w_k,
            g, m, T_min, T_max, rho, eps, I_B, I_B_inv, moment_coeffs, force_coeffs)
        phi_dot1 = omega_k

        # diagnostics at state k (stage 1 = values at x_k, same code as the dynamics), for plotting
        V_a_k, e_a_k, alpha_k, beta_k, qbar_k = air_data(v_k, w_k, R_k, rho, eps)
        acc_hist[k, e, j] = v_dot1
        omega_dot_hist[k, e, j] = omega_dot1
        alpha_hist[k, e, j] = alpha_k
        beta_hist[k, e, j] = beta_k
        V_a_hist[k, e, j] = V_a_k

        # stage 2: half step with the stage-1 slopes (= half Lie-Euler step for R)
        phi2 = 0.5 * dt * phi_dot1
        R2 = R_k @ so3_exp(phi2)
        v2 = v_k + 0.5 * dt * v_dot1
        omega2 = omega_k + 0.5 * dt * omega_dot1
        p_dot2, v_dot2, omega_dot2, V_a2 = derivatives(v2, R2, omega2, T_k, u_sat, f_k, w_k,
            g, m, T_min, T_max, rho, eps, I_B, I_B_inv, moment_coeffs, force_coeffs)
        phi_dot2 = phi_dot(phi2, omega2)

        # stage 3: half step with the stage-2 slopes
        phi3 = 0.5 * dt * phi_dot2
        R3 = R_k @ so3_exp(phi3)
        v3 = v_k + 0.5 * dt * v_dot2
        omega3 = omega_k + 0.5 * dt * omega_dot2
        p_dot3, v_dot3, omega_dot3, V_a3 = derivatives(v3, R3, omega3, T_k, u_sat, f_k, w_k,
            g, m, T_min, T_max, rho, eps, I_B, I_B_inv, moment_coeffs, force_coeffs)
        phi_dot3 = phi_dot(phi3, omega3)

        # stage 4: full step with the stage-3 slopes
        phi4 = dt * phi_dot3
        R4 = R_k @ so3_exp(phi4)
        v4 = v_k + dt * v_dot3
        omega4 = omega_k + dt * omega_dot3
        p_dot4, v_dot4, omega_dot4, V_a4 = derivatives(v4, R4, omega4, T_k, u_sat, f_k, w_k,
            g, m, T_min, T_max, rho, eps, I_B, I_B_inv, moment_coeffs, force_coeffs)
        phi_dot4 = phi_dot(phi4, omega4)

        if wp.min(wp.min(V_a1, V_a2), wp.min(V_a3, V_a4)) < eps:
            low_airspeed[e, j] = 1

        # weighted averages, then one update per state
        p_next = p_k + (dt / 6.0) * (p_dot1 + 2.0 * p_dot2 + 2.0 * p_dot3 + p_dot4)
        v_next = v_k + (dt / 6.0) * (v_dot1 + 2.0 * v_dot2 + 2.0 * v_dot3 + v_dot4)
        omega_next = omega_k + (dt / 6.0) * (omega_dot1 + 2.0 * omega_dot2 + 2.0 * omega_dot3 + omega_dot4)
        phi_next = (dt / 6.0) * (phi_dot1 + 2.0 * phi_dot2 + 2.0 * phi_dot3 + phi_dot4)
        R_next = orthonormalise(R_k @ so3_exp(phi_next))

        p[e, j] = p_next
        v[e, j] = v_next
        R[e, j] = R_next
        omega[e, j] = omega_next

        p_hist[k + 1, e, j] = p_next
        v_hist[k + 1, e, j] = v_next
        R_hist[k + 1, e, j] = R_next
        omega_hist[k + 1, e, j] = omega_next