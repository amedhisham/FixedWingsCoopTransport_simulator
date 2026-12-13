import numpy as np
from sim.params import AIRCRAFT_PARTS, LOAD_BOX

# Aircraft shape for the 3D replay (PROJECT_PLAN.md §9.8): simple boxes in body (FLU) axes, for looks only.
# To be swapped for a proper 3D model later; only this file changes.
# One box as a mesh: 8 corners and 12 triangles (2 per face), centre c and half-extents h, in body (FLU) axes.
def box_mesh(c, h):
    sx, sy, sz = np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")
    corners = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1) * np.asarray(h) + np.asarray(c)
    # corner index = 4*ix + 2*iy + iz, with i = 0 for -1 and 1 for +1
    faces = [(0, 1, 3, 2), (4, 6, 7, 5),   # x = -h, x = +h
             (0, 4, 5, 1), (2, 3, 7, 6),   # y = -h, y = +h
             (0, 2, 6, 4), (1, 5, 7, 3)]   # z = -h, z = +h
    tris = [t for a, b, c_, d in faces for t in ((a, b, c_), (a, c_, d))]
    return corners, np.array(tris)


# Merge boxes into one mesh: stack the corners, shift each box's triangle indices by the corners before it.
# parts: list of (centre, half-extents).
def combine_meshes(parts):
    points, tris = [], []
    for c, h in parts:
        p, t = box_mesh(c, h)
        tris.append(t + sum(len(q) for q in points))
        points.append(p)
    return np.vstack(points).astype(np.float32), np.vstack(tris).astype(np.int32)

def aircraft_mesh():
    return combine_meshes(AIRCRAFT_PARTS)

def load_mesh():
    return combine_meshes([((0.0, 0.0, 0.0), LOAD_BOX["half"])])

# Static reference scene for the replay: ground slab at z = 0, grid lines, and random towers (looks only).
# All sizes in metres, world axes (z up). `center` = (x, y) of the scene centre.
def ground_mesh(center, half_size, thickness=1.0):
    return box_mesh((center[0], center[1], -thickness / 2.0), (half_size, half_size, thickness / 2.0))

def ground_grid(center, half_size, spacing):
    ticks = np.arange(-half_size, half_size + 1e-6, spacing)
    starts, ends = [], []
    for t in ticks:
        starts += [(center[0] + t, center[1] - half_size, 0.1), (center[0] - half_size, center[1] + t, 0.1)]
        ends   += [(center[0] + t, center[1] + half_size, 0.1), (center[0] + half_size, center[1] + t, 0.1)]
    return np.array(starts, dtype=np.float32), np.array(ends, dtype=np.float32)

def towers_mesh(center, half_size, n=30, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(n):
        x, y = center + rng.uniform(-half_size, half_size, size=2)
        h = rng.uniform(50.0, 200.0)
        parts.append(((x, y, h / 2.0), (10.0, 10.0, h / 2.0)))       # 20 m x 20 m base, height h
    return combine_meshes(parts)                                     # same merge routine as the aircraft