import warp as wp
from .params import MomentCoeffs

# Module 1, aerodynamic torque: SIM_MODEL_NOTES.md §1.1 (paper eqs. 27, 12 without D_omega) with the B&M moment
# model (eqs. 4.5, 4.15, 4.16) evaluated verbatim in FRD, the "FRD sandwich" (§1.3b). Coefficients as printed.
# Inputs: air data (alpha, beta, V_a, qbar), omega^B = (p, q, r), deflections u = (d_a, d_e, d_r), coefficients, eps.
@wp.func
def aero_torque(alpha: float, beta: float, V_a: float, qbar: float, omega_B: wp.vec3, u: wp.vec3,
                c: MomentCoeffs, eps: float):
    V = wp.max(V_a, eps)
    # FLU -> FRD: T = diag(1, -1, -1)
    p = omega_B[0]
    q = -omega_B[1]
    r = -omega_B[2]
    d_a = u[0]
    d_e = u[1]
    d_r = u[2]

    Cl = c.Cl0 + c.Cl_beta * beta + c.Cl_p * (c.b / (2.0 * V)) * p + c.Cl_r * (c.b / (2.0 * V)) * r \
        + c.Cl_da * d_a + c.Cl_dr * d_r
    Cm = c.Cm0 + c.Cm_alpha * alpha + c.Cm_q * (c.c_bar / (2.0 * V)) * q + c.Cm_de * d_e
    Cn = c.Cn0 + c.Cn_beta * beta + c.Cn_p * (c.b / (2.0 * V)) * p + c.Cn_r * (c.b / (2.0 * V)) * r \
        + c.Cn_da * d_a + c.Cn_dr * d_r

    # B&M moments in FRD (l, m, n), then FRD -> FLU with T
    m_FRD = qbar * c.S * wp.vec3(c.b * Cl, c.c_bar * Cm, c.b * Cn)
    return wp.vec3(m_FRD[0], -m_FRD[1], -m_FRD[2])

# Module 2, rotational dynamics: SIM_MODEL_NOTES.md §2.1 (paper eq. 3).
# Inputs: one aircraft's omega^B, the torques tau_aero^B, tau_prop^B, tau_ext^B; constants I_B and its inverse.
# Returns the derivative omega_dot^B. The attitude update (eq. 1) is done by the caller.
@wp.func
def rotational_dynamics(omega_k: wp.vec3, tau_aero_B: wp.vec3, tau_prop_B: wp.vec3, tau_ext_B: wp.vec3,
                        I_B: wp.mat33, I_B_inv: wp.mat33):
    tau_B = tau_aero_B + tau_prop_B + tau_ext_B
    omega_dot = I_B_inv @ (tau_B - wp.cross(omega_k, I_B @ omega_k))
    return omega_dot

# Attitude update tools: SIM_MODEL_NOTES.md §2.1 (discretisation of eq. 1).
# so3_exp: exponential of a rotation vector phi (Rodrigues; Taylor series below theta = 1e-2).
@wp.func
def so3_exp(phi: wp.vec3):
    theta = wp.length(phi)
    Omega = wp.skew(phi)
    A = 1.0 - theta * theta / 6.0 + theta * theta * theta * theta / 120.0
    B = 0.5 - theta * theta / 24.0 + theta * theta * theta * theta / 720.0
    if theta >= 1.0e-2:
        A = wp.sin(theta) / theta
        h = wp.sin(0.5 * theta) / theta
        B = 2.0 * h * h
    return wp.identity(n=3, dtype=float) + A * Omega + B * (Omega @ Omega)

# RK4 on SO(3): SIM_MODEL_NOTES.md §2.6 (points 3-5).
# phi_dot: rate of the rotation vector phi, phi_dot = J_r(phi)^-1 omega.
# J_r from Forster et al. 2017; inverted numerically. Taylor series below theta = 1e-2.
@wp.func
def phi_dot(phi: wp.vec3, omega: wp.vec3):
    theta = wp.length(phi)
    t2 = theta * theta
    Phi = wp.skew(phi)
    a = 0.5 - t2 / 24.0 + t2 * t2 / 720.0
    b = 1.0 / 6.0 - t2 / 120.0 + t2 * t2 / 5040.0
    if theta >= 1.0e-2:
        h = wp.sin(0.5 * theta) / theta
        a = 2.0 * h * h
        b = (theta - wp.sin(theta)) / (t2 * theta)
    J_r = wp.identity(n=3, dtype=float) - a * Phi + b * (Phi @ Phi)
    return wp.inverse(J_r) @ omega

# orthonormalise: Gram-Schmidt on the columns (c, s, n), to remove round-off drift from SO(3).
@wp.func
def orthonormalise(R: wp.mat33):
    Rt = wp.transpose(R)
    c = wp.normalize(Rt[0])
    s = wp.normalize(Rt[1] - wp.dot(c, Rt[1]) * c)
    n = wp.cross(c, s)
    return wp.matrix_from_cols(c, s, n)