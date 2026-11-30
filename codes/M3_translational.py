import numpy as np
import warp as wp

wp.init()

@wp.kernel
def step_translational(
    p: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    p_hist: wp.array2d(dtype=wp.vec3),
    v_hist: wp.array2d(dtype=wp.vec3),
    k: int,
    dt: float,
    g: float,
):
    i = wp.tid()

    p_k = p[i]
    v_k = v[i]

    a_k = wp.vec3(0.0, 0.0, -g)

    v_next = v_k + dt * a_k
    p_next = p_k + dt * v_k

    p[i] = p_next
    v[i] = v_next

    p_hist[k + 1, i] = p_next
    v_hist[k + 1, i] = v_next

device = "cuda:0"
N = 4
dt = 0.01
T_end = 10.0
n_steps = int(round(T_end / dt))
g = 9.81

p0_np = np.zeros((N, 3), dtype=np.float32)
p0_np[:, 2] = 1000.0

v0_np = np.zeros((N, 3), dtype=np.float32)
v0_np[:, 0] = np.linspace(10.0, 25.0, N)
v0_np[:, 2] = np.linspace(-5.0, 5.0, N)

p = wp.array(p0_np, dtype=wp.vec3, device=device)
v = wp.array(v0_np, dtype=wp.vec3, device=device)

p_hist = wp.zeros((n_steps + 1, N), dtype=wp.vec3, device=device)
v_hist = wp.zeros((n_steps + 1, N), dtype=wp.vec3, device=device)

wp.copy(p_hist[0], p)
wp.copy(v_hist[0], v)

for k in range(n_steps):
    wp.launch(
        step_translational,
        dim=N,
        inputs=[p, v, p_hist, v_hist, k, dt, g],
        device=device,
    )

wp.synchronize_device(device)

print(p.numpy())