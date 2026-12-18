"""Preview a 60 mm lift from the recorded seated pose. No execution client."""

from copy import deepcopy
import json
import math
from pathlib import Path

from geometry_msgs.msg import Quaternion
from moveit_msgs.msg import DisplayTrajectory, MoveItErrorCodes, OrientationConstraint
from moveit_msgs.srv import GetCartesianPath, GetPlanningScene
from rclpy.qos import DurabilityPolicy, QoSProfile
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from plan_y2m_right_boundary import FRAME, GROUP, JOINTS, TIP, TOPIC, Y_MIN, Z_MIN, boundary, fk
from preview_y2m_live import MODEL, request, sample_for


TILT_TOL = math.radians(1.0)
UP = np.array([0.0, 0.0, 1.0])
REFERENCE = Path(__file__).resolve().parents[2] / "docs/y2m_right_fixture_seated_reference_20261208.json"


def rotation(q):
    return Rotation.from_quat([q.x, q.y, q.z, q.w])


def level_boundary(orientation):
    """Allow yaw about the near-vertical wrist axis; check exact tilt separately."""
    normal = rotation(orientation).inv().apply(UP)
    axis = int(np.argmax(np.abs(normal)))
    if abs(normal[axis]) < math.cos(math.radians(1.0)):
        raise RuntimeError("Reference lacks a near-vertical wrist axis")
    tolerances = [TILT_TOL] * 3
    tolerances[axis] = math.pi
    constraint = OrientationConstraint(
        link_name=TIP, orientation=orientation, weight=1.0,
        absolute_x_axis_tolerance=tolerances[0],
        absolute_y_axis_tolerance=tolerances[1],
        absolute_z_axis_tolerance=tolerances[2],
        parameterization=OrientationConstraint.ROTATION_VECTOR,
    )
    constraint.header.frame_id = FRAME
    rules = boundary()
    rules.orientation_constraints = [constraint]
    return rules


def main():
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    rclpy.init()
    node = rclpy.create_node("y2m_fixture_lift_plan_only", enable_rosout=False,
                             start_parameter_services=False)
    try:
        request_scene = GetPlanningScene.Request()
        request_scene.components.components = 3
        scene = request(node, GetPlanningScene, "/get_planning_scene", request_scene).scene
        if scene.robot_model_name != MODEL:
            raise RuntimeError(f"Unexpected model: {scene.robot_model_name}")
        start = scene.robot_state
        slot = {k: i for i, k in enumerate(start.joint_state.name)}
        for name, q in zip(ref["joint_state"]["names"], ref["joint_state"]["positions_rad"]):
            start.joint_state.position[slot[name]] = q
        origin = fk(node, start).pose
        recorded = ref["base_link_corroboration"]
        xyz = lambda p: np.array([p.position.x, p.position.y, p.position.z])
        if np.linalg.norm(xyz(origin) - recorded["position_m"]) > 0.002:
            raise RuntimeError("Recorded fixture point does not match current model/body configuration")
        reference = Quaternion(**dict(zip("xyzw", recorded["orientation_xyzw"])))
        if (rotation(reference).inv() * rotation(origin.orientation)).magnitude() > TILT_TOL:
            raise RuntimeError("Recorded orientation differs from model FK")
        target = deepcopy(origin)
        target.position.z += 0.06
        req = GetCartesianPath.Request(
            start_state=start, group_name=GROUP, link_name=TIP,
            waypoints=[target], max_step=0.005, avoid_collisions=True,
            path_constraints=level_boundary(reference),
        )
        req.header.frame_id = FRAME
        result = request(node, GetCartesianPath, "/compute_cartesian_path", req)
        if result.error_code.val != MoveItErrorCodes.SUCCESS or result.fraction < 0.99999:
            raise RuntimeError(f"Incomplete lift: code {result.error_code.val}, fraction {result.fraction}")
        tr = result.solution.joint_trajectory
        if sorted(tr.joint_names) != sorted(JOINTS) or len(tr.points) < 2:
            raise RuntimeError("Unexpected trajectory joints or point count")
        tests = []
        ref_normal = rotation(reference).inv().apply(UP)
        sample = deepcopy(start)
        for a, b in zip(tr.points, tr.points[1:]):
            if max(abs(u - v) for u, v in zip(a.positions, b.positions)) > 0.12:
                raise RuntimeError("Unexpected joint jump")
            for t in (0.0, 0.5, 1.0):
                for name, u, v in zip(tr.joint_names, a.positions, b.positions):
                    sample.joint_state.position[slot[name]] = u + t * (v - u)
                p = fk(node, sample).pose
                normal = rotation(p.orientation).inv().apply(UP)
                tilt = math.acos(float(np.clip(np.dot(ref_normal, normal), -1, 1)))
                if not np.all(np.isfinite(xyz(p))) or p.position.y < Y_MIN or p.position.z < Z_MIN:
                    raise RuntimeError("Sampled path violates the wrist workspace bounds")
                tests.append((xyz(p), tilt))
        drift = max(np.linalg.norm(p[:2] - xyz(origin)[:2]) for p, _ in tests)
        tilt = max(a for _, a in tests)
        if drift > 0.002 or tilt > TILT_TOL or np.linalg.norm(tests[-1][0] - xyz(target)) > 0.002:
            raise RuntimeError("Sampled path violates lift or tilt tolerance")
        print(f"Lift {origin.position.z*1000:.3f} -> {target.position.z*1000:.3f} mm; "
              f"{len(tr.points)} waypoints, {len(tests)} FK checks; "
              f"XY deviation {drift*1000:.4f} mm, tilt error {math.degrees(tilt):.4f} deg",
              flush=True)
        pub = node.create_publisher(DisplayTrajectory, TOPIC,
                                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        preview = DisplayTrajectory(model_id=MODEL, trajectory=[result.solution], trajectory_start=start)
        pub.publish(preview)
        node.create_timer(2.0, lambda: pub.publish(preview))
        sample_for(node, 4.0)
        print(f"Preview subscribers: {pub.get_subscription_count()}. No execution requested.", flush=True)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
