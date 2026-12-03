import warp as wp
from .air_data import air_data
from .translational import aero_force, translational_dynamics
from .rotational import aero_torque, rotational_dynamics, so3_exp, orthonormalise
from .params import MomentCoeffs, ForceCoeffs

@wp.kernel
def step(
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
    low_airspeed: wp.array2d(dtype=int),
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

    for j in range(n):
        p_k = p[e, j]
        v_k = v[e, j]
        R_k = R[e, j]
        omega_k = omega[e, j]

        V_a, e_a_B, alpha, beta, q = air_data(v_k, w[e, j], R_k, rho, eps)
        if V_a < eps:
            low_airspeed[e, j] = 1


        u_k = u[e, j]
        u_sat = wp.vec3(wp.clamp(u_k[0], -delta_max[0], delta_max[0]),
                        wp.clamp(u_k[1], -delta_max[1], delta_max[1]),
                        wp.clamp(u_k[2], -delta_max[2], delta_max[2]))
        tau_aero_B = aero_torque(alpha, beta, V_a, q, omega_k, u_sat, moment_coeffs, eps)        
        F_aero_B = aero_force(alpha, beta, V_a, q, omega_k, u_sat, force_coeffs, eps)
        zero3 = wp.vec3(0.0, 0.0, 0.0)

        p_dot, v_dot = translational_dynamics(v_k, R_k, T[e, j], F_aero_B, f_ext[e, j], g, m, T_min, T_max)
        omega_dot = rotational_dynamics(omega_k, tau_aero_B, zero3, zero3, I_B, I_B_inv)

        p_next = p_k + dt * p_dot
        v_next = v_k + dt * v_dot
        omega_next = omega_k + dt * omega_dot
        R_next = orthonormalise(R_k @ so3_exp(dt * omega_k))

        p[e, j] = p_next
        v[e, j] = v_next
        R[e, j] = R_next
        omega[e, j] = omega_next

        p_hist[k + 1, e, j] = p_next
        v_hist[k + 1, e, j] = v_next
        R_hist[k + 1, e, j] = R_next
        omega_hist[k + 1, e, j] = omega_next