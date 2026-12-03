import warp as wp
from .params import ForceCoeffs


# Module 3, translational dynamics: SIM_MODEL_NOTES.md §3.1 (paper eqs. 13, 11, 2, 1).
# Inputs: one aircraft's v^W, R (body -> world), thrust command T_cmd, F_aero^B, f_ext^W; constants g, m, T_min, T_max.
# Returns the derivatives (p_dot, v_dot). Integration is done by the caller (one global scheme for all states).
@wp.func
def translational_dynamics(v_k: wp.vec3, R_k: wp.mat33, T_cmd: float, F_aero_B: wp.vec3, f_ext_W: wp.vec3,
                           g: float, m: float, T_min: float, T_max: float):
    T_sat = wp.clamp(T_cmd, T_min, T_max)
    F_prop_B = wp.vec3(T_sat, 0.0, 0.0)
    F_W = R_k @ (F_prop_B + F_aero_B) + f_ext_W
    v_dot = wp.vec3(0.0, 0.0, -g) + F_W / m
    p_dot = v_k
    return p_dot, v_dot

# B&M lift coefficient with stall, eqs. 4.8-4.10 (SIM_MODEL_NOTES.md §3.6). Depends on alpha only (no FRD/FLU issue).
# sigma in the overflow-safe form: sigma = 1 - e^(2 M alpha0) / ((1 + a)(1 + b)), identical to eq. 4.10.
@wp.func
def lift_coeff(alpha: float, c: ForceCoeffs):
    a = wp.exp(-c.M * (alpha - c.alpha0))
    b = wp.exp(c.M * (alpha + c.alpha0))
    sigma = 1.0 - wp.exp(2.0 * c.M * c.alpha0) / ((1.0 + a) * (1.0 + b))
    CL_lin = c.CL0 + c.CL_alpha * alpha
    CL_plate = 2.0 * wp.sign(alpha) * wp.sin(alpha) * wp.sin(alpha) * wp.cos(alpha)
    return (1.0 - sigma) * CL_lin + sigma * CL_plate

# B&M drag coefficient, eq. 4.11 (SIM_MODEL_NOTES.md §3.6): parasitic + induced drag, AR = b^2 / S.
@wp.func
def drag_coeff(alpha: float, c: ForceCoeffs):
    AR = c.b * c.b / c.S
    CL_lin = c.CL0 + c.CL_alpha * alpha
    return c.CD_p + CL_lin * CL_lin / (wp.pi * c.e * AR)


# Module 3, aerodynamic force: B&M force model, eqs. 4.19 and 4.18 (aerodynamic part), evaluated verbatim in FRD,
# the "FRD sandwich" (SIM_MODEL_NOTES.md §1.3b, §3.6). Coefficients as printed. Returns F_aero^B in FLU.
@wp.func
def aero_force(alpha: float, beta: float, V_a: float, qbar: float, omega_B: wp.vec3, u: wp.vec3,
               c: ForceCoeffs, eps: float):
    V = wp.max(V_a, eps)
    # FLU -> FRD: T = diag(1, -1, -1)
    p = omega_B[0]
    q = -omega_B[1]
    r = -omega_B[2]
    d_a = u[0]
    d_e = u[1]
    d_r = u[2]

    CL = lift_coeff(alpha, c)
    CD = drag_coeff(alpha, c)
    ca = wp.cos(alpha)
    sa = wp.sin(alpha)

    # eq. 4.19: lift and drag rotated into body axes
    CX = -CD * ca + CL * sa
    CX_q = -c.CD_q * ca + c.CL_q * sa
    CX_de = -c.CD_de * ca + c.CL_de * sa
    CZ = -CD * sa - CL * ca
    CZ_q = -c.CD_q * sa - c.CL_q * ca
    CZ_de = -c.CD_de * sa - c.CL_de * ca

    # eq. 4.18, aerodynamic part, FRD
    fx = qbar * c.S * (CX + CX_q * (c.c_bar / (2.0 * V)) * q + CX_de * d_e)
    fy = qbar * c.S * (c.CY0 + c.CY_beta * beta + c.CY_p * (c.b / (2.0 * V)) * p + c.CY_r * (c.b / (2.0 * V)) * r
                       + c.CY_da * d_a + c.CY_dr * d_r)
    fz = qbar * c.S * (CZ + CZ_q * (c.c_bar / (2.0 * V)) * q + CZ_de * d_e)

    # FRD -> FLU
    return wp.vec3(fx, -fy, -fz)