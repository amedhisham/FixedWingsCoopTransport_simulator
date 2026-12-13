import numpy as np
import warp as wp
import newton
from .meshes import aircraft_mesh, ground_mesh, ground_grid, towers_mesh, load_mesh

# 3D replay of recorded flights with Newton's viewer (PROJECT_PLAN.md §9.8). Host side, not part of the simulator.

# Recorded (p, R) -> viewer poses. A wp.transform is (position, quaternion); R -> quaternion by Warp's built-in.
# One thread per (step k, environment e, aircraft j).
@wp.kernel
def poses_kernel(p_hist: wp.array3d(dtype=wp.vec3), R_hist: wp.array3d(dtype=wp.mat33),
                 xforms: wp.array3d(dtype=wp.transform)):
    k, e, j = wp.tid()
    xforms[k, e, j] = wp.transform(p_hist[k, e, j], wp.quat_from_matrix(R_hist[k, e, j]))



# Static reference scene (looks only, no collisions): ground slab at z = 0, grid lines, random towers.
# center = (x, y) of the scene centre, the middle of the 2 km start box by default.
def draw_scene(viewer, device, center=(1000.0, 1000.0), half_size=5000.0, grid_spacing=200.0):
    center = np.asarray(center, dtype=np.float32)

    def as_wp(points, tris):
        return (wp.array(points.astype(np.float32), dtype=wp.vec3, device=device),
                wp.array(tris.ravel().astype(np.int32), dtype=wp.int32, device=device))

    viewer.log_mesh("/scene/ground", *as_wp(*ground_mesh(center, half_size)), color=(0.35, 0.5, 0.3))
    viewer.log_mesh("/scene/towers", *as_wp(*towers_mesh(center, half_size)), color=(0.6, 0.6, 0.65))
    s, e = ground_grid(center, half_size, grid_spacing)
    viewer.log_lines("/scene/grid", wp.array(s, dtype=wp.vec3, device=device),
                     wp.array(e, dtype=wp.vec3, device=device), (0.2, 0.2, 0.2), width=1.0)


# Replay recorded states in Rerun: each aircraft as the simple mesh at its recorded pose, plus its body axes
# (x nose red, y left wing green, z up blue). Every `every`-th step is drawn; `scale` enlarges the mesh for
# overview shots only (1 = true size). Opens the native Rerun app, which stays open after the script ends.
def replay(p_hist, R_hist, dt, ids, every=10, scale=1.0, axis_len=1.0,
           load=None, cable_shapes=None):
    
    device = p_hist.device
    es = [e for e, j in ids]                       # selected environments
    js = [j for e, j in ids]                       # selected aircraft
    n_inst = len(ids)

    # all poses of the run at once (chunk 3)
    xforms = wp.empty(p_hist.shape, dtype=wp.transform, device=device)
    wp.launch(poses_kernel, dim=p_hist.shape, inputs=[p_hist, R_hist, xforms], device=device)

    viewer = newton.viewer.ViewerRerun(serve_web_viewer=False, keep_historical_data=True)
    # static scene, logged once at t = 0 (Rerun shows the latest value at every later time)
    viewer.begin_frame(0.0)
    draw_scene(viewer, device)
    viewer.end_frame()
    
    # register the aircraft mesh once (hidden = template only), then draw instances of it
    pts, tris = aircraft_mesh()
    viewer.log_mesh("/aircraft_mesh", wp.array(pts, dtype=wp.vec3, device=device),
                    wp.array(tris.ravel(), dtype=wp.int32, device=device), color=(0.8, 0.8, 0.85), hidden=True)
    scales = wp.full(1, wp.vec3(scale, scale, scale), dtype=wp.vec3, device=device)

    # load of each shown environment (load: the Load struct, cable_shapes: CableSim.shape() every `every` steps)
    envs = sorted(set(es))
    if load is not None:
        pts_L, tris_L = load_mesh()
        viewer.log_mesh("/load_mesh", wp.array(pts_L, dtype=wp.vec3, device=device),
                        wp.array(tris_L.ravel(), dtype=wp.int32, device=device), color=(0.85, 0.5, 0.15), hidden=True)
        xf_L = wp.empty((*load.p_hist.shape, 1), dtype=wp.transform, device=device)
        wp.launch(poses_kernel, dim=xf_L.shape, device=device,
                  inputs=[load.p_hist.reshape(xf_L.shape), load.R_hist.reshape(xf_L.shape), xf_L])
        xf_L = xf_L.numpy()[:, :, 0]

    # body-axis line colours: per aircraft x red, y green, z blue
    axis_colors = wp.array(np.tile(np.eye(3), (n_inst, 1)), dtype=wp.vec3, device=device)

    # keep only the selected (environment, aircraft) pairs: shape (steps, n_inst, ...)
    xf_np = xforms.numpy()[:, es, js]
    p_np = p_hist.numpy()[:, es, js]
    R_np = R_hist.numpy()[:, es, js]
    
    for k in range(0, p_hist.shape[0], every):
        viewer.begin_frame(k * dt)
        for i, (e, j) in enumerate(ids):            # one entity per aircraft, so the camera can track it
            viewer.log_instances(f"/aircraft/env{e}_ac{j}", "/aircraft_mesh",
                                 wp.array(xf_np[k, i:i + 1], dtype=wp.transform, device=device), scales, None, None)
        
        P = p_np[k].reshape(-1, 3)                       # positions, one row per aircraft
        Rk = R_np[k].reshape(-1, 3, 3)
        starts = np.repeat(P, 3, axis=0)                 # each aircraft's position, 3 times (one per axis)
        ends = starts + axis_len * np.transpose(Rk, (0, 2, 1)).reshape(-1, 3)   # + columns of R = body axes
        viewer.log_lines("/body_axes", wp.array(starts, dtype=wp.vec3, device=device),
                         wp.array(ends, dtype=wp.vec3, device=device), axis_colors, width=0.02)
        if load is not None:
            for e in envs:
                viewer.log_instances(f"/load/env{e}", "/load_mesh",
                                     wp.array(xf_L[k, e:e + 1], dtype=wp.transform, device=device), scales, None, None)
                pts_c = cable_shapes[k // every][e]                  # (n_air, n_seg + 2, 3)
                viewer.log_lines(f"/cables/env{e}",
                                 wp.array(pts_c[:, :-1].reshape(-1, 3), dtype=wp.vec3, device=device),
                                 wp.array(pts_c[:, 1:].reshape(-1, 3), dtype=wp.vec3, device=device),
                                 (0.95, 0.85, 0.2), width=0.03)
        viewer.end_frame()
    return viewer