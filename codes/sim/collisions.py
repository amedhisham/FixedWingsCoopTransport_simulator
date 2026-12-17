import numpy as np
import warp as wp
import newton
from .load import Load
from .cables import Cables

# Our pose (p, R) of each aircraft -> Newton's body pose (position + quaternion), so collide() sees where the
# aircraft are now. R -> quaternion by Warp's built-in (same conversion as the replay). One thread per
# (environment, aircraft), written to that aircraft's body through our table body_of (§0.4 point 5).
@wp.kernel
def sync_poses_kernel(p: wp.array2d(dtype=wp.vec3), R: wp.array2d(dtype=wp.mat33),
                      body_of: wp.array2d(dtype=wp.int32), body_q: wp.array(dtype=wp.transform)):
    e, j = wp.tid()
    body_q[body_of[e, j]] = wp.transform(p[e, j], wp.quat_from_matrix(R[e, j]))

# Same for the load: its body is column n_air of body_of, after the aircraft.
@wp.kernel
def sync_load_kernel(L: Load, body_of: wp.array2d(dtype=wp.int32), n_air: int, body_q: wp.array(dtype=wp.transform)):
    e = wp.tid()
    body_q[body_of[e, n_air]] = wp.transform(L.p[e], wp.quat_from_matrix(L.R[e]))

# Same for the cables: free segment s of cable i, from the cable simulation (local) to the world: + the cable's origin.
# body_of holds the first segment of each cable (columns after the load), the others follow it.
@wp.kernel
def sync_cables_kernel(C: Cables, cable_q: wp.array(dtype=wp.transform), body_of: wp.array2d(dtype=wp.int32),
                       n_air: int, body_q: wp.array(dtype=wp.transform)):
    e, i, s = wp.tid()
    X = cable_q[C.first_body[e, i] + 1 + s]                    # + 1: skip the load holder
    body_q[body_of[e, n_air + 1 + i] + s] = wp.transform(wp.transform_get_translation(X) + C.o[e, i],
                                                         wp.transform_get_rotation(X))

# Apply one contact's separation d to one aircraft body b (SIM_MODEL_NOTES.md §0.4 point 4):
# d <= d_crash -> crash (flags, freeze); d_crash < d <= d_warn -> near miss (smallest d kept). b < 0 or not an
# aircraft (env_of = -1) -> nothing.
@wp.func
def record_contact(b: int, d: float, reason: int, k_state: int, d_crash: float, d_warn: float,
                   env_of: wp.array(dtype=wp.int32), obj_of: wp.array(dtype=wp.int32),
                   done: wp.array(dtype=int), env_crash_step: wp.array(dtype=int),
                   crash_step: wp.array2d(dtype=int), crash_reason: wp.array2d(dtype=int),
                   near_miss_hist: wp.array3d(dtype=float)):
    if b < 0:
        return
    e = env_of[b]
    j = obj_of[b]
    if e < 0:
        return
    if d <= d_crash:
        crash_step[e, j] = k_state
        crash_reason[e, j] = reason
        env_crash_step[e] = k_state
        done[e] = 1
    elif d <= d_warn:
        wp.atomic_min(near_miss_hist, k_state, e, j, d)

# One thread per contact slot; only the first contact_count[0] are valid this step. For each contact: separation d
# (Newton's contact_surface_separation, §0.4 point 4), then record it for each aircraft involved.
@wp.kernel
def crash_kernel(contact_count: wp.array(dtype=wp.int32),
                 shape0: wp.array(dtype=wp.int32), shape1: wp.array(dtype=wp.int32),
                 point0: wp.array(dtype=wp.vec3), point1: wp.array(dtype=wp.vec3),
                 normal: wp.array(dtype=wp.vec3),
                 margin0: wp.array(dtype=float), margin1: wp.array(dtype=float),
                 shape_body: wp.array(dtype=wp.int32), body_q: wp.array(dtype=wp.transform),
                 env_of: wp.array(dtype=wp.int32), obj_of: wp.array(dtype=wp.int32),
                 k_state: int, d_crash: float, d_warn: float,
                 done: wp.array(dtype=int), env_crash_step: wp.array(dtype=int),
                 crash_step: wp.array2d(dtype=int), crash_reason: wp.array2d(dtype=int),
                 near_miss_hist: wp.array3d(dtype=float)):
    i = wp.tid()
    if i >= contact_count[0]:
        return

    # bodies of the two shapes (-1 = static: the ground plane)
    b0 = shape_body[shape0[i]]
    b1 = shape_body[shape1[i]]

    # environment of this contact (aircraft of one contact share a world; the ground has none)
    e = -1
    if b0 >= 0:
        e = env_of[b0]
    if b1 >= 0:
        e = env_of[b1]
    if e < 0:
        return
    c = env_crash_step[e]
    if c >= 0 and c < k_state:     # crashed at an earlier check: frozen, ignore
        return

    # separation: contact points body frame -> world, then d = n . (x1 - x0) - (m0 + m1)
    X0 = wp.transform_identity()
    X1 = wp.transform_identity()
    if b0 >= 0:
        X0 = body_q[b0]
    if b1 >= 0:
        X1 = body_q[b1]
    x0 = wp.transform_point(X0, point0[i])
    x1 = wp.transform_point(X1, point1[i])
    d = wp.dot(normal[i], x1 - x0) - (margin0[i] + margin1[i])

    # what each side hit: the object number of the other side, -1 = ground
    hit0 = -1
    hit1 = -1
    if b1 >= 0:
        hit0 = obj_of[b1]
    if b0 >= 0:
        hit1 = obj_of[b0]

    record_contact(b0, d, hit0, k_state, d_crash, d_warn, env_of, obj_of,
                   done, env_crash_step, crash_step, crash_reason, near_miss_hist)
    record_contact(b1, d, hit1, k_state, d_crash, d_warn, env_of, obj_of,
                   done, env_crash_step, crash_step, crash_reason, near_miss_hist)

# Collision detection with Newton (SIM_MODEL_NOTES.md §0.4): Newton's CollisionPipeline as a detector only, no
# contact physics. Aircraft = kinematic bodies (Newton never moves them, we set their poses each step), each with
# the airframe boxes; one Newton world per environment (never checked against each other); a ground plane at z = 0
# outside all worlds (shared, checked against every world). Newton's detection gap = d_warn (§0.4 point 4).

# One cable: a thin capsule per free segment (poses come later, from sync_cables_kernel). Pairs that always touch are
# not checked: neighbouring segments, the first segment with the load, the last one with its own carrier.
def add_cable(builder, cable, load_body, carrier_body, cfg):
    half = 0.5 * cable["L"] / cable["n_seg"]
    shapes = []
    for s in range(cable["n_seg"]):
        b = builder.add_body(is_kinematic=True)
        shapes.append(builder.add_shape_capsule(b, radius=0.5 * cable["d"], half_height=half, cfg=cfg))   # along z
    ignore = list(zip(shapes[:-1], shapes[1:]))
    ignore += [(shapes[0], x) for x in builder.body_shapes[load_body]]
    ignore += [(shapes[-1], x) for x in builder.body_shapes[carrier_body]]
    for s0, s1 in ignore:
        builder.add_shape_collision_filter_pair(s0, s1)

def build_collision_model(parts, N_env, n_air, d_warn, device, load=None, cable=None):
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(gap=d_warn)          # pairs closer than d_warn are reported

    # objects per environment: aircraft, then the load, then one cable per aircraft
    n_obj = n_air + (load is not None) + (n_air if cable is not None else 0)
    body_of = np.zeros((N_env, n_obj), dtype=np.int32)         # our table: (env, object) -> Newton body
    for e in range(N_env):
        builder.begin_world()
        for j in range(n_air):
            b = builder.add_body(is_kinematic=True, label=f"env{e}_ac{j}")
            for c, h in parts:                                 # the boxes, placed in the body frame
                builder.add_shape_box(b, xform=wp.transform(c, wp.quat_identity()),
                                      hx=h[0], hy=h[1], hz=h[2], cfg=cfg)
            body_of[e, j] = b
        if load is not None:
            b = builder.add_body(is_kinematic=True, label=f"env{e}_load")
            hx, hy, hz = load["half"]
            builder.add_shape_box(b, hx=hx, hy=hy, hz=hz, cfg=cfg)
            body_of[e, n_air] = b
        if cable is not None:
            for i in range(n_air):
                add_cable(builder, cable, body_of[e, n_air], body_of[e, i], cfg)
                body_of[e, n_air + 1 + i] = builder.body_count - cable["n_seg"]      # its first segment

        builder.end_world()

    builder.add_ground_plane(cfg=cfg)                          # outside all worlds: shared

    model = builder.finalize(device=device)

    # inverse tables: Newton body -> (env, aircraft); -1 = not an aircraft
    env_of = np.full(model.body_count, -1, dtype=np.int32)
    obj_of = np.full(model.body_count, -1, dtype=np.int32)
    for e in range(N_env):
        for j in range(n_obj):
            n_b = cable["n_seg"] if j > n_air else 1           # bodies of this object: a cable has one per segment
            env_of[body_of[e, j]:body_of[e, j] + n_b] = e
            obj_of[body_of[e, j]:body_of[e, j] + n_b] = j

    state = model.state()                                      # holds body_q, the poses we write each step
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()                             # contact buffer sized for this pipeline
    return (model, state, pipeline, contacts, wp.array(body_of, dtype=wp.int32, device=device),
            wp.array(env_of, dtype=wp.int32, device=device), wp.array(obj_of, dtype=wp.int32, device=device))