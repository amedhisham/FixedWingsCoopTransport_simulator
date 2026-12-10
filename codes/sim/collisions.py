import numpy as np
import warp as wp
import newton

# Our pose (p, R) of each aircraft -> Newton's body pose (position + quaternion), so collide() sees where the
# aircraft are now. R -> quaternion by Warp's built-in (same conversion as the replay). One thread per
# (environment, aircraft), written to that aircraft's body through our table body_of (§0.4 point 5).
@wp.kernel
def sync_poses_kernel(p: wp.array2d(dtype=wp.vec3), R: wp.array2d(dtype=wp.mat33),
                      body_of: wp.array2d(dtype=wp.int32), body_q: wp.array(dtype=wp.transform)):
    e, j = wp.tid()
    body_q[body_of[e, j]] = wp.transform(p[e, j], wp.quat_from_matrix(R[e, j]))

# Apply one contact's separation d to one aircraft body b (SIM_MODEL_NOTES.md §0.4 point 4):
# d <= d_crash -> crash (flags, freeze); d_crash < d <= d_warn -> near miss (smallest d kept). b < 0 or not an
# aircraft (env_of = -1) -> nothing.
@wp.func
def record_contact(b: int, d: float, reason: int, k_state: int, d_crash: float, d_warn: float,
                   env_of: wp.array(dtype=wp.int32), air_of: wp.array(dtype=wp.int32),
                   done: wp.array(dtype=int), env_crash_step: wp.array(dtype=int),
                   crash_step: wp.array2d(dtype=int), crash_reason: wp.array2d(dtype=int),
                   near_miss_hist: wp.array3d(dtype=float)):
    if b < 0:
        return
    e = env_of[b]
    j = air_of[b]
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
                 env_of: wp.array(dtype=wp.int32), air_of: wp.array(dtype=wp.int32),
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

    reason = 2                                           # aircraft-aircraft
    if b0 < 0 or b1 < 0:
        reason = 1                                       # ground

    record_contact(b0, d, reason, k_state, d_crash, d_warn, env_of, air_of,
                   done, env_crash_step, crash_step, crash_reason, near_miss_hist)
    record_contact(b1, d, reason, k_state, d_crash, d_warn, env_of, air_of,
                   done, env_crash_step, crash_step, crash_reason, near_miss_hist)

# Collision detection with Newton (SIM_MODEL_NOTES.md §0.4): Newton's CollisionPipeline as a detector only, no
# contact physics. Aircraft = kinematic bodies (Newton never moves them, we set their poses each step), each with
# the airframe boxes; one Newton world per environment (never checked against each other); a ground plane at z = 0
# outside all worlds (shared, checked against every world). Newton's detection gap = d_warn (§0.4 point 4).

def build_collision_model(parts, N_env, n_air, d_warn, device):
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(gap=d_warn)          # pairs closer than d_warn are reported

    body_of = np.zeros((N_env, n_air), dtype=np.int32)         # our table: (env, aircraft) -> Newton body
    for e in range(N_env):
        builder.begin_world()
        for j in range(n_air):
            b = builder.add_body(is_kinematic=True, label=f"env{e}_ac{j}")
            for c, h in parts:                                 # the boxes, placed in the body frame
                builder.add_shape_box(b, xform=wp.transform(c, wp.quat_identity()),
                                      hx=h[0], hy=h[1], hz=h[2], cfg=cfg)
            body_of[e, j] = b
        builder.end_world()
    builder.add_ground_plane(cfg=cfg)                          # outside all worlds: shared

    model = builder.finalize(device=device)

    # inverse tables: Newton body -> (env, aircraft); -1 = not an aircraft
    env_of = np.full(model.body_count, -1, dtype=np.int32)
    air_of = np.full(model.body_count, -1, dtype=np.int32)
    for e in range(N_env):
        for j in range(n_air):
            env_of[body_of[e, j]] = e
            air_of[body_of[e, j]] = j

    state = model.state()                                      # holds body_q, the poses we write each step
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()                             # contact buffer sized for this pipeline
    return (model, state, pipeline, contacts, wp.array(body_of, dtype=wp.int32, device=device),
            wp.array(env_of, dtype=wp.int32, device=device), wp.array(air_of, dtype=wp.int32, device=device))