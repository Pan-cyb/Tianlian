"""B: tilt toward world -X during transfer, then descend and release tilted."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


DEFAULT_ANGLE_DEG = 10.0


def placement_targets(runtime, profile, release, local_body):
    if not getattr(runtime, "supports_b_placement_tilt", False) or profile["id"] != "B":
        return None
    angle_deg = profile["pick_place"].get("placement_tilt_angle_deg", DEFAULT_ANGLE_DEG)
    if angle_deg == 0:
        return None
    release, local_body = np.asarray(release), np.asarray(local_body)
    upright = release.copy()
    # The optional staging regrasp must finish with a vertical grip before transfer.
    if np.linalg.norm(upright[:3, 2] - [0, 0, -1]) > np.sin(np.radians(2)):
        raise ValueError("B placement requires a vertical grip before transfer; use staging regrasp")
    before = upright @ local_body
    # Positive world-Y rotation maps the downward tool axis to (-sin(a), 0, -cos(a)).
    angle = angle_deg
    tilted = upright.copy()
    tilted[:3, :3] = Rotation.from_euler("y", angle, degrees=True).as_matrix() @ upright[:3, :3]
    shift = float((tilted @ local_body)[0, 3] - before[0, 3])
    hover = tilted.copy()
    hover[2, 3] = max(profile["pick_place"]["hover_tip_z_mm"], upright[2, 3] + 10)
    return dict(hover=hover, tilted_release=tilted, upright_release=upright,
                world_y_deg=angle, center_shift_x_mm=shift)


def rotation_guard(start, target):
    start, target = np.asarray(start), np.asarray(target)
    delta = Rotation.from_matrix(target[:3, :3] @ start[:3, :3].T).as_rotvec()
    length = float(np.linalg.norm(delta))
    if np.linalg.norm(target[:3, 3] - start[:3, 3]) > 2 or length > np.radians(31):
        raise ValueError("placement rotation requires a fixed TCP and <=31 degree rotation")

    def guard(pose):
        if np.linalg.norm(pose[:3, 3] - start[:3, 3]) > 2:
            raise ValueError("TCP translated during preseat straighten")
        actual = Rotation.from_matrix(pose[:3, :3] @ start[:3, :3].T).as_rotvec()
        u = float(actual @ delta / max(length**2, 1e-12))
        error = np.linalg.norm(actual - np.clip(u, 0, 1) * delta)
        if not -.1 <= u <= 1.1 or error > np.radians(.5):
            raise ValueError("preseat rotation left the intended orientation arc")
        return {}
    return guard


def plan_rotation(runtime, target):
    """Separate rotational Cartesian planner; existing fixed-orientation policy stays strict."""
    from moveit_msgs.srv import GetCartesianPath
    motion = runtime.motion
    start = runtime.current()
    guard = rotation_guard(start, target)
    target = target.copy()
    target[:3, 3] = start[:3, 3]  # Hold measured TCP; final descent corrects residual endpoint error.
    request = GetCartesianPath.Request()
    request.header.frame_id = runtime.base_frame
    request.group_name, request.link_name = motion.group_name, runtime.spec["tool_link"]
    request.start_state = motion.state()
    slerp = Slerp([0, 1], Rotation.from_matrix(np.array([start[:3, :3], target[:3, :3]])))
    request.waypoints = []
    for u in np.linspace(0, 1, 11)[1:]:
        pose = target.copy()
        pose[:3, :3] = slerp(u).as_matrix()
        request.waypoints.append(motion.pose(pose))
    request.max_step, request.jump_threshold = .002, 0.0
    request.revolute_jump_threshold, request.prismatic_jump_threshold = .15, .002
    request.avoid_collisions = True
    if not motion.cart_client.wait_for_service(timeout_sec=2):
        raise ValueError("Cartesian planning service unavailable")
    response = motion.wait(motion.cart_client.call_async(request), 15)
    if response.error_code.val != 1 or response.fraction < .999999:
        raise ValueError(f"preseat rotation incomplete: fraction={response.fraction}")
    path = response.solution.joint_trajectory
    motion.trajectory_scales[id(path)] = 1.0
    motion.cartesian_plan_geometry.pop(id(path), None)
    motion.verify_general_path(path, target)
    motion.audit_pose_path(path, guard)
    return path


def assert_body_orientation(runtime, local_body, upright_release, angle):
    wanted = Rotation.from_euler("y", angle, degrees=True).as_matrix() @ (
        upright_release @ local_body)[:3, :3]
    actual = (runtime.current() @ local_body)[:3, :3]
    error = np.degrees(Rotation.from_matrix(wanted.T @ actual).magnitude())
    if error > 2:
        raise ValueError(f"B placement orientation error {error:.3f}deg")
