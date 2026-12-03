import warp as wp


# B&M aerodynamic moment model coefficients, FRD as printed (used via the FRD sandwich, SIM_MODEL_NOTES.md §1.3b).
@wp.struct
class MomentCoeffs:
    Cl0: float
    Cl_beta: float
    Cl_p: float
    Cl_r: float
    Cl_da: float
    Cl_dr: float
    Cm0: float
    Cm_alpha: float
    Cm_q: float
    Cm_de: float
    Cn0: float
    Cn_beta: float
    Cn_p: float
    Cn_r: float
    Cn_da: float
    Cn_dr: float
    b: float
    c_bar: float
    S: float


# Aerosonde, FRD, as printed in the mavsim repository (aerosonde_parameters.py):
# https://github.com/randybeard/mavsim_public
AEROSONDE_FRD = {
    "Cl0": 0.0, "Cl_beta": -0.13, "Cl_p": -0.51, "Cl_r": 0.25, "Cl_da": 0.17, "Cl_dr": 0.0024,
    "Cm0": 0.0135, "Cm_alpha": -2.74, "Cm_q": -38.21, "Cm_de": -0.99,
    "Cn0": 0.0, "Cn_beta": 0.073, "Cn_p": 0.069, "Cn_r": -0.095, "Cn_da": -0.011, "Cn_dr": -0.069,
    "b": 2.8956, "c_bar": 0.18994, "S": 0.55, "CL0": 0.23, "CL_alpha": 5.61, "CL_q": 7.95, "CL_de": 0.13,
    "CD_p": 0.043, "CD_q": 0.0, "CD_de": 0.0135,
    "M": 50.0, "alpha0": 0.47, "e": 0.9,
    "CY0": 0.0, "CY_beta": -0.98, "CY_p": 0.0, "CY_r": 0.0, "CY_da": 0.075, "CY_dr": 0.19,
}


# B&M aerodynamic force model coefficients, FRD as printed (used via the FRD sandwich, SIM_MODEL_NOTES.md §3.6).
@wp.struct
class ForceCoeffs:
    CL0: float
    CL_alpha: float
    CL_q: float
    CL_de: float
    CD_p: float
    CD_q: float
    CD_de: float
    M: float
    alpha0: float
    e: float
    CY0: float
    CY_beta: float
    CY_p: float
    CY_r: float
    CY_da: float
    CY_dr: float
    b: float
    c_bar: float
    S: float

# Fill a coefficient struct from the printed values, unchanged (no sign conversion: FRD sandwich, §1.3b).
def coeffs_from_dict(struct_type, values):
    c = struct_type()
    for name in struct_type.vars:
        setattr(c, name, values[name])
    return c