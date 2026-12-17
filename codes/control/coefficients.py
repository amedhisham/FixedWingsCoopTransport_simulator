import numpy as np


# The simulator's lift and drag curves in NumPy (copies of sim/translational.py lift_coeff, drag_coeff: B&M eqs. 4.8-4.11,
# stall blending included). c: the airframe dict. Returns two functions of alpha, for solve_alpha_thrust.
def simulator_curves(c):
    AR = c["b"] ** 2 / c["S"]

    def C_L(alpha):
        a = np.exp(-c["M"] * (alpha - c["alpha0"]))
        b = np.exp(c["M"] * (alpha + c["alpha0"]))
        sigma = 1.0 - np.exp(2.0 * c["M"] * c["alpha0"]) / ((1.0 + a) * (1.0 + b))   # blend: 0 before stall, 1 after
        CL_lin = c["CL0"] + c["CL_alpha"] * alpha
        CL_plate = 2.0 * np.sign(alpha) * np.sin(alpha) ** 2 * np.cos(alpha)
        return (1.0 - sigma) * CL_lin + sigma * CL_plate

    def C_D(alpha):
        CL_lin = c["CL0"] + c["CL_alpha"] * alpha
        return c["CD_p"] + CL_lin**2 / (np.pi * c["e"] * AR)

    return C_L, C_D