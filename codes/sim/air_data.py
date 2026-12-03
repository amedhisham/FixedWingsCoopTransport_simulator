import warp as wp


# Shared air data block: SIM_MODEL_NOTES.md §0.2 (paper eqs. 4, 5, 6, 8, 9).
# Inputs: one aircraft's v^W, w^W, R (body -> world), and constants rho, eps.
# Returns: V_a (true airspeed), e_a^B (regularised direction), alpha, beta, q (regularised dynamic pressure).
@wp.func
def air_data(v_W: wp.vec3, w_W: wp.vec3, R: wp.mat33, rho: float, eps: float):
    v_a_B = wp.transpose(R) @ (v_W - w_W)
    V_a = wp.length(v_a_B)
    V_eps = wp.max(V_a, eps)
    e_a_B = v_a_B / V_eps
    q = 0.5 * rho * V_eps * V_eps
    alpha = wp.atan2(-v_a_B[2], v_a_B[0])
    beta = wp.atan2(-v_a_B[1], wp.sqrt(v_a_B[0] * v_a_B[0] + v_a_B[2] * v_a_B[2]))
    return V_a, e_a_B, alpha, beta, q