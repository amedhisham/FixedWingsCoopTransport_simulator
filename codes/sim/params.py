import warp as wp
import numpy as np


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
# "da_max": 0.5, "de_max": 0.5, "dr_max": 0.5, "T_min": 0.0, "T_max": 1.0e6
# the values above are dummy placeholders, not sourced from the repo, so I
# just put any values to run the code
AEROSONDE_FRD = {
    "Cl0": 0.0, "Cl_beta": -0.13, "Cl_p": -0.51, "Cl_r": 0.25, "Cl_da": 0.17, "Cl_dr": 0.0024,
    "Cm0": 0.0135, "Cm_alpha": -2.74, "Cm_q": -38.21, "Cm_de": -0.99,
    "Cn0": 0.0, "Cn_beta": 0.073, "Cn_p": 0.069, "Cn_r": -0.095, "Cn_da": -0.011, "Cn_dr": -0.069,
    "b": 2.8956, "c_bar": 0.18994, "S": 0.55, "CL0": 0.23, "CL_alpha": 5.61, "CL_q": 7.95, "CL_de": 0.13,
    "CD_p": 0.043, "CD_q": 0.0, "CD_de": 0.0135,
    "M": 50.0, "alpha0": 0.47, "e": 0.9,
    "CY0": 0.0, "CY_beta": -0.98, "CY_p": 0.0, "CY_r": 0.0, "CY_da": 0.075, "CY_dr": 0.19,
    "m": 11.0, "Jx": 0.8244, "Jy": 1.135, "Jz": 1.759, "Jxz": 0.1204,
    "da_max": 0.5, "de_max": 0.5, "dr_max": 0.5, "T_min": 0.0, "T_max": 1.0e6,
}

# Aircraft geometry as boxes (centre, half-extents) in body FLU axes, origin at the CoM: nose = +x, left wing = +y,
# up = +z. Used for collision detection (SIM_MODEL_NOTES.md §0.4) AND the replay mesh: one source for both.
# Span 2.9 m and chord 0.19 m from the Aerosonde (b, c_bar); fuselage and tail sizes are rough (§0.4 point 3).
AIRCRAFT_PARTS = [
    ((0.10, 0.0, 0.0),  (0.85, 0.06, 0.06)),    # fuselage, 1.7 m long
    ((0.0, 0.0, 0.03),  (0.095, 1.45, 0.01)),   # wing, 2.9 m span, 0.19 m chord, slightly above the fuselage axis
    ((-0.70, 0.0, 0.0), (0.08, 0.35, 0.008)),   # horizontal tail, 0.7 m span
    ((-0.70, 0.0, 0.12), (0.08, 0.008, 0.12)),  # vertical tail, sticks up (+z): shows which way is up
]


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

# Inertia: B&M's J (FRD, as printed) -> I_B in FLU by the rigid-body transform T = diag(1, -1, -1)
# (SIM_MODEL_NOTES.md §1.3b, §2.2). Returns numpy float64; the caller casts to wp.mat33.
def inertia_FLU(values):
    J_FRD = np.array([[values["Jx"],   0.0,          -values["Jxz"]],
                      [0.0,            values["Jy"],  0.0          ],
                      [-values["Jxz"], 0.0,           values["Jz"] ]])
    T = np.diag([1.0, -1.0, -1.0])
    return T @ J_FRD @ T.T


# Load: uniform solid box (SIM_MODEL_NOTES.md §0.7). Body axes at the CoM, up = +z.
# Wide (5 m) so that carriers (wingspan 2.9 m) can fly straight above their attachment points.
LOAD_BOX = {
    "m": 10.0,
    "half": (2.5, 2.5, 0.1),              # half-sides: box 5 x 5 x 0.2 m
    "attach": [( 2.5,  2.5, 0.1),         # cable attachment points b_i: the 4 top corners
               (-2.5,  2.5, 0.1),
               (-2.5, -2.5, 0.1),
               ( 2.5, -2.5, 0.1)],
}

# Solid cuboid inertia about its CoM: I_xx = m (b^2 + c^2) / 12, with full sides a, b, c
def inertia_box(load):
    a, b, c = (2.0 * h for h in load["half"])
    return load["m"] / 12.0 * np.diag([b*b + c*c, a*a + c*c, a*a + b*b])

# Cable: nylon-like (CABLE_SIMULATION_NOTES.md §12a). E is a bulk polymer value, not a rope value: to source, with d.
CABLE = {
    "L": 30.0,          # length [m]
    "n_seg": 30,        # free segments, 1 m each
    "d": 0.002,         # diameter [m]
    "rho": 1140.0,      # density [kg/m^3]
    "E": 3.0e9,         # Young's modulus [Pa]
    "l_hold": 0.1,      # holder length [m]
    "tau": 0.0045,      # damping time c/k [s]: ~2.8 % damping ratio, ballpark (CABLE_SIMULATION_NOTES.md §12d point 7)
}