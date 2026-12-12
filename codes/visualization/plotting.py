import numpy as np
import matplotlib.pyplot as plt
import warnings


# Host-side post-processing and plots. Kinematics only (no aero model here): PROJECT_PLAN.md §7.1b.
# Arrays: time on axis 0, last axes = vector/matrix components, one aircraft at a time.

# ZYX Euler angles of R in FLU, R = Rz(yaw) Ry(pitch) Rx(roll). pitch > 0 = nose down, yaw > 0 = nose left.
# Gimbal lock at pitch = +-90 deg: roll and yaw are then not separately defined (only roll +- yaw), so warn.
def euler_zyx(R, lock_tol=0.999):
    s = R[:, 2, 0]
    near_lock = np.abs(s) > lock_tol
    if near_lock.any():
        warnings.warn(f"euler_zyx: |pitch| > {np.degrees(np.arcsin(lock_tol)):.1f} deg (near gimbal lock) at "
                      f"{near_lock.sum()} of {len(s)} samples; roll and yaw are unreliable there.")
    pitch = -np.arcsin(np.clip(s, -1.0, 1.0))
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    return roll, pitch, yaw

# Flight path angle (velocity above the horizontal) and course (velocity direction in the horizontal plane).
def flight_path(v):
    speed = np.linalg.norm(v, axis=1)
    gamma = np.arcsin(np.clip(v[:, 2] / np.maximum(speed, 1e-9), -1.0, 1.0))
    chi = np.arctan2(v[:, 1], v[:, 0])
    return speed, gamma, chi

# Energy: translational kinetic, rotational kinetic, potential (z up), total.
def energy(p, v, omega, m, I_B, g):
    E_kin = 0.5 * m * np.sum(v * v, axis=1)
    E_rot = 0.5 * np.einsum("ti,ij,tj->t", omega, I_B, omega)
    E_pot = m * g * p[:, 2]
    return E_kin, E_rot, E_pot, E_kin + E_rot + E_pot



# Generic: stacked panels sharing the time axis. rows = list of (ylabel, [(t, y, label), ...]).
def _panels(title, rows):
    fig, axes = plt.subplots(len(rows), 1, sharex=True, figsize=(9, 2.4 * len(rows)))
    axes = np.atleast_1d(axes)
    for ax, (ylabel, lines) in zip(axes, rows):
        for t, y, label in lines:
            ax.plot(t, y, label=label)
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("t [s]")
    fig.suptitle(title)
    fig.tight_layout()
    return fig

XYZ = ("x", "y", "z")

def plot_translation(t, t_d, p, v, acc, title="Translation (world, FLU / z up)"):
    return _panels(title, [
        ("position [m]",       [(t,   p[:, i],   XYZ[i]) for i in range(3)]),
        ("velocity [m/s]",     [(t,   v[:, i],   XYZ[i]) for i in range(3)]),
        ("acceleration [m/s²]", [(t_d, acc[:, i], XYZ[i]) for i in range(3)]),
    ])

def plot_rotation(t, t_d, R, omega, omega_dot, title="Rotation (body, FLU)"):
    roll, pitch, yaw = euler_zyx(R)
    return _panels(title, [
        ("Euler ZYX [deg]", [(t, np.degrees(roll), "roll (x)"), (t, np.degrees(pitch), "pitch (y, + nose down)"),
                             (t, np.degrees(np.unwrap(yaw)), "yaw (z, + nose left)")]),
        ("ω [rad/s]",       [(t,   omega[:, i],     XYZ[i]) for i in range(3)]),
        ("ω̇ [rad/s²]",      [(t_d, omega_dot[:, i], XYZ[i]) for i in range(3)]),
    ])

def plot_flight(t, t_d, v, alpha, beta, V_a, title="Air data and flight path"):
    speed, gamma, chi = flight_path(v)
    return _panels(title, [
        ("speed [m/s]",  [(t_d, V_a, "airspeed V_a"), (t, speed, "ground speed ‖v‖")]),
        ("α, β [deg]",   [(t_d, np.degrees(alpha), "α"), (t_d, np.degrees(beta), "β")]),
        ("γ, χ [deg]",   [(t, np.degrees(gamma), "flight path γ"), (t, np.degrees(np.unwrap(chi)), "course χ")]),
    ])

def plot_inputs(t_d, T, u, title="Inputs (commanded)"):
    return _panels(title, [
        ("thrust T [N]",      [(t_d, T, "T")]),
        ("deflections [deg]", [(t_d, np.degrees(u[:, i]), name) for i, name in enumerate(("δ_a", "δ_e", "δ_r"))]),
    ])

def plot_energy(t, p, v, omega, m, I_B, g, title="Energy"):
    E_kin, E_rot, E_pot, E_tot = energy(p, v, omega, m, I_B, g)
    return _panels(title, [
        ("energy [J]", [(t, E_kin, "kinetic"), (t, E_rot, "rotational"), (t, E_pot, "potential"), (t, E_tot, "total")]),
    ])

def plot_trajectory_3d(p, title="Trajectory"):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection="3d")
    ax.plot(p[:, 0], p[:, 1], p[:, 2])
    ax.scatter(*p[0], color="g", label="start")
    ax.scatter(*p[-1], color="r", label="end")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    # Equal scale on all axes: same range on x, y, z (the largest extent of the flight), centred on the data.
    center = 0.5 * (p.max(axis=0) + p.min(axis=0))
    half = 0.5 * np.max(p.max(axis=0) - p.min(axis=0))
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.legend()
    ax.set_title(title)
    return fig


# Crash markings (SIM_MODEL_NOTES §0.4 point 1): in every time panel a red dashed line at the crash time and red
# shading after it; a red ✕ at the crash point in the 3D plot; the label (reason) in the legend and the title.
def mark_crash(figs, t_c, t_end, label, p_c):
    for f in figs:
        for ax in f.axes:
            if ax.name == "3d":
                ax.scatter(*p_c, color="r", marker="x", s=120, label=label)
            else:
                ax.axvline(t_c, color="r", linestyle="--", label=label)
                ax.axvspan(t_c, t_end, color="r", alpha=0.1)
            ax.legend(loc="best", fontsize=8)
        f.suptitle(f"{f.get_suptitle()} | {label} at t = {t_c:.2f} s", color="r")

# Load and cables of one environment. T_load, T_carrier: tension at each cable's two ends, shape (n_steps + 1, n_air).
def plot_load(t, p, v, R, T_load, T_carrier, title="Load and cables"):
    roll, pitch, yaw = (np.degrees(a) for a in euler_zyx(R))
    return _panels(title, [
        ("p - p(0) [m]", [(t, p[:, i] - p[0, i], "xyz"[i]) for i in range(3)]),
        ("v [m/s]", [(t, v[:, i], "xyz"[i]) for i in range(3)]),
        ("attitude [deg]", [(t, roll, "roll"), (t, pitch, "pitch"), (t, yaw, "yaw")]),
        ("tension, load end [N]", [(t, T_load[:, i], f"cable {i}") for i in range(T_load.shape[1])]),
        ("tension, carrier end [N]", [(t, T_carrier[:, i], f"cable {i}") for i in range(T_carrier.shape[1])])])
