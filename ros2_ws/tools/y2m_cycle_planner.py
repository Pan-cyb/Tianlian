"""Both-arm pose planning with virtual full-state handoffs; no execution APIs."""

from copy import deepcopy
import hashlib
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from run_y2m_loading import save
from y2m_cycle_geometry import arm_joints, make_fk, pose_matrix
from y2m_path_validation import validate_path_states
from y2m_trajectory_chain import endpoint_state
from execute_y2m_checked_hover import slow_trajectory


def solve_pose(fk, state, arm, goal, bounds, *, orientation_free=False):
    names = arm_joints(arm)
    js = state["joint_state"]
    slots = [js["name"].index(name) for name in names]
    initial = np.array([js["position"][i] for i in slots])
    lower, upper = bounds
    rng = np.random.default_rng(11)

    def residual(q):
        sample = deepcopy(state)
        for index, value in zip(slots, q):
            sample["joint_state"]["position"][index] = float(value)
        actual = fk(sample)
        rotation = Rotation.from_matrix(goal[:3, :3].T @ actual[:3, :3]).as_rotvec()
        if orientation_free:
            return np.r_[10.*(actual[:3, 3]-goal[:3, 3]), .005*rotation,
                         .0005*(q-initial)]
        return np.r_[actual[:3, 3]-goal[:3, 3], rotation]

    best = None
    for attempt in range(10):
        seed = np.clip(initial, lower+1e-8, upper-1e-8) if attempt == 0 else rng.uniform(lower, upper)
        solution = least_squares(residual, seed, bounds=(lower, upper),
                                 max_nfev=400, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        actual_state = deepcopy(state)
        for index, value in zip(slots, solution.x):
            actual_state["joint_state"]["position"][index] = float(value)
        actual = fk(actual_state)
        position = np.linalg.norm(actual[:3, 3]-goal[:3, 3])
        angle = Rotation.from_matrix(goal[:3, :3].T @ actual[:3, :3]).magnitude()
        if position < .001 and (orientation_free or angle < np.radians(.2)):
            score = np.max(np.abs(solution.x-initial))
            if best is None or score < best[0]:
                best = (score, solution.x)
            if attempt == 0:
                break
    if best is None:
        raise RuntimeError(f"No checked numeric IK for {arm} wrist candidate")
    return best[1]


def normalize_plan_trajectory(trajectory, start, arm, factor):
    """Represent a checked stationary result for validation, never for an action."""
    result = deepcopy(trajectory)
    tr = result["joint_trajectory"]
    points = tr["points"]
    no_motion = len(points) == 1
    if no_motion:
        if tr["joint_names"] != arm_joints(arm):
            raise ValueError("Single-point result has the wrong arm joints")
        if result.get("multi_dof_joint_trajectory", {}).get("points"):
            raise ValueError("Single-point result contains multi-DOF motion")
        point = points[0]
        for field in ("positions", "velocities", "accelerations"):
            values = np.asarray(point.get(field, []), float)
            if values.shape != (7,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid single-point {field}")
        stamp = point["time_from_start"]
        if stamp["sec"] != 0 or stamp["nanosec"] != 0:
            raise ValueError("Single-point result is not at time zero")
        js = start["joint_state"]
        current = dict(zip(js["name"], js["position"]))
        if max(abs(current[n]-q) for n, q in
               zip(tr["joint_names"], point["positions"])) > 1e-8:
            raise ValueError("Single-point result would change the requested start")
        if any(abs(v) > 1e-8 for key in ("velocities", "accelerations") for v in point[key]):
            raise ValueError("Single-point result is not stationary")
        # Only a numerical representation for existing path validators.
        # The raw single point is preserved, and execution must not send it.
        duplicate = deepcopy(point)
        duplicate["time_from_start"] = dict(sec=0, nanosec=1000000)
        points.append(duplicate)
    return slow_trajectory(result, factor, arm=arm), no_motion


class CyclePlanner:
    def __init__(self, model_path, *, namespace="", velocity_scale=1., acceleration_scale=1.):
        import rclpy
        self.rclpy = rclpy
        self.owns_ros = not rclpy.ok()
        if self.owns_ros:
            rclpy.init()
        self.node = rclpy.create_node("y2m_cycle_plan_only", enable_rosout=False,
                                     start_parameter_services=False)
        self.namespace = namespace.rstrip("/")
        self.clients = {}
        self.model = str(model_path)
        self.fk = {arm: make_fk(model_path, arm) for arm in ("left", "right")}
        joints = {j.get("name"): j.find("limit") for j in ET.parse(model_path).getroot().findall("joint")}
        self.bounds = {
            arm: tuple(np.array([float(joints[n].get(key)) for n in arm_joints(arm)])
                       for key in ("lower", "upper")) for arm in ("left", "right")}
        if not (0 < velocity_scale <= 1 and 0 < acceleration_scale <= 1):
            raise ValueError("Cycle velocity/acceleration scales must be in (0,1]")
        self.velocity_scale, self.acceleration_scale = velocity_scale, acceleration_scale
        self.checked_model = False

    def call(self, kind, suffix, request, timeout=40.):
        name = self.namespace+suffix
        if name not in self.clients:
            client = self.node.create_client(kind, name)
            self.clients[name] = client
            if not client.wait_for_service(timeout_sec=5.):
                raise RuntimeError(f"Planning service unavailable: {name}")
        future = self.clients[name].call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        if not future.done():
            future.cancel()
            raise RuntimeError(f"Planning service timeout: {name}")
        return future.result()

    def scene(self):
        from moveit_msgs.msg import PlanningSceneComponents
        from moveit_msgs.srv import GetPlanningScene
        return self.call(GetPlanningScene, "/get_planning_scene", GetPlanningScene.Request(
            components=PlanningSceneComponents(components=1023))).scene

    def synchronized_scene(self):
        """Use fresh driver joints, not a scene snapshot captured while settling."""
        from sensor_msgs.msg import JointState
        from rclpy.qos import qos_profile_sensor_data
        latest = {}
        names = arm_joints("left") + arm_joints("right")

        def receive(message):
            stamp = message.header.stamp.sec*10**9+message.header.stamp.nanosec
            positions = dict(zip(message.name, message.position))
            if (abs(time.time_ns()-stamp) <= 10**9
                    and all(n in positions and np.isfinite(positions[n]) for n in names)):
                latest.update(positions=positions, stamp_ns=stamp,
                              received_monotonic_s=time.monotonic())

        subscription = self.node.create_subscription(
            JointState, "/tl_driver/current_joint_states", receive, qos_profile_sensor_data)
        deadline = time.monotonic()+3.
        try:
            while time.monotonic() < deadline:
                scene = self.scene()
                if latest and time.monotonic()-latest["received_monotonic_s"] <= .5:
                    js = scene.robot_state.joint_state
                    values = dict(zip(js.name, js.position))
                    if all(n in values and abs(values[n]-latest["positions"][n]) <= .002
                           for n in names):
                        js.position = [latest["positions"].get(n, q)
                                       for n, q in zip(js.name, js.position)]
                        js.velocity = []
                        js.effort = []
                        return scene
                self.rclpy.spin_once(self.node, timeout_sec=.02)
            raise RuntimeError("Planning scene did not synchronize with fresh dual-arm feedback")
        finally:
            self.node.destroy_subscription(subscription)

    def verify_model(self):
        if self.checked_model:
            return
        from rcl_interfaces.srv import GetParameters
        response = self.call(GetParameters, "/move_group/get_parameters",
                             GetParameters.Request(names=["robot_description"]))
        if response.values[0].string_value != Path(self.model).read_text():
            raise RuntimeError("Planning model differs from candidate model")
        self.checked_model = True

    def plan(self, step, state, scene, output):
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import Constraints, JointConstraint, MotionPlanRequest, RobotState
        from moveit_msgs.srv import GetMotionPlan, GetCartesianPath, GetStateValidity
        from rosidl_runtime_py.convert import message_to_ordereddict
        from rosidl_runtime_py.set_message import set_message_fields
        output.mkdir(parents=True, exist_ok=False)
        arm, goal = step["arm"], pose_matrix(step["target"])
        names, fk = arm_joints(arm), self.fk[arm]
        report = dict(operation=step["name"], arm=arm, execution_requested=False,
                      endpoint_valid=False, plan_code=None, cartesian=step["cartesian"],
                      target_wrist=step["target"], simulation_only_fastening=True,
                      velocity_scale=self.velocity_scale, acceleration_scale=self.acceleration_scale)
        free = step.get("orientation_free", False)
        report["user_orientation_constraint"] = "none" if free else "fixed"
        report["orientation_constraint"] = (
            "hold_selected_start_during_cartesian" if free and step["cartesian"]
            else "free_endpoint" if free else "fixed")
        begin = time.monotonic()
        try:
            self.verify_model()
            start = RobotState()
            set_message_fields(start, deepcopy(state))
            start.is_diff = False
            start.joint_state.velocity = []
            start.joint_state.effort = []
            save(output / "start_state.json", message_to_ordereddict(start))
            if step["cartesian"]:
                initial = fk(state)
                if free:
                    # No prescribed left-tool heading: choose the segment's
                    # current heading for this Cartesian interpolation only.
                    goal[:3, :3] = initial[:3, :3]
                orientation = Slerp([0., 1.], Rotation.from_matrix(
                    np.array([initial[:3, :3], goal[:3, :3]])))
                waypoints = []
                for f in np.linspace(0., 1., 17)[1:]:
                    p = Pose()
                    p.position.x, p.position.y, p.position.z = map(
                        float, (1-f)*initial[:3, 3]+f*goal[:3, 3])
                    q = orientation([f]).as_quat()[0]
                    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, q)
                    waypoints.append(p)
                request = GetCartesianPath.Request(
                    group_name=f"arm{arm}_group", link_name=f"{arm}_tl_robot_link7",
                    start_state=start, waypoints=waypoints, max_step=.003,
                    revolute_jump_threshold=.08, avoid_collisions=True)
                request.header.frame_id = "base_link"
                response = self.call(GetCartesianPath, "/compute_cartesian_path", request)
                report.update(plan_code=response.error_code.val, fraction=response.fraction)
                trajectory = message_to_ordereddict(response.solution)
                save(output / "raw_trajectory.json", trajectory)
                if response.error_code.val != 1 or response.fraction < .99999:
                    raise RuntimeError(f"Incomplete {step['name']} Cartesian path: {response.fraction}")
            else:
                if step.get("goal_joint_state"):
                    saved = step["goal_joint_state"]
                    mapping = dict(zip(saved["name"], saved["position"]))
                    q = np.array([mapping[n] for n in names])
                    if np.any(q < self.bounds[arm][0]) or np.any(q > self.bounds[arm][1]):
                        raise RuntimeError("Saved home joints exceed model limits")
                else:
                    q = solve_pose(fk, state, arm, goal, self.bounds[arm], orientation_free=free)
                motion = MotionPlanRequest(
                    group_name=f"arm{arm}_group", pipeline_id="ompl", start_state=start,
                    num_planning_attempts=3, allowed_planning_time=10.,
                    max_velocity_scaling_factor=self.velocity_scale,
                    max_acceleration_scaling_factor=self.acceleration_scale,
                    goal_constraints=[Constraints(joint_constraints=[
                        JointConstraint(joint_name=n, position=float(v), tolerance_above=.0003,
                                        tolerance_below=.0003, weight=1.) for n, v in zip(names, q)])])
                request = GetMotionPlan.Request(motion_plan_request=motion)
                response = self.call(GetMotionPlan, "/plan_kinematic_path", request).motion_plan_response
                report["plan_code"] = response.error_code.val
                trajectory = message_to_ordereddict(response.trajectory)
                save(output / "raw_trajectory.json", trajectory)
                if response.error_code.val != 1:
                    raise RuntimeError(f"Motion planning failed for {step['name']}: {response.error_code.val}")
            # Humble GetCartesianPath has no scaling fields. Stretch its
            # returned timing; never invent unsupported request attributes.
            factor = max(1./self.velocity_scale, 1./np.sqrt(self.acceleration_scale)) \
                if step["cartesian"] else 1.
            trajectory, no_motion = normalize_plan_trajectory(trajectory, state, arm, factor)
            report["no_motion_required"] = no_motion
            if no_motion:
                report["stationary_validation_representation"] = True
            report["cartesian_time_scale"] = factor
            tr = trajectory["joint_trajectory"]
            start_map = dict(zip(start.joint_state.name, start.joint_state.position))
            if max(abs(start_map[n]-q) for n, q in zip(names, tr["points"][0]["positions"])) > .002:
                raise RuntimeError("Cycle trajectory differs from requested start")
            endpoint = endpoint_state(state, trajectory)
            actual = fk(endpoint)
            position_error = float(np.linalg.norm(actual[:3, 3]-goal[:3, 3]))
            orientation_error = float(Rotation.from_matrix(goal[:3, :3].T @ actual[:3, :3]).magnitude())
            if position_error > .002 or (not free and orientation_error > np.radians(.5)):
                raise RuntimeError("Cycle endpoint does not match the candidate")
            samples = []
            initial = fk(state)
            floor = .774033
            if step["name"] == "left_home":
                # The recorded left parking pose is below the tabletop. Its
                # one-time approach needs separate physical clearance review.
                floor = min(floor, initial[2, 3]-.002)
                report["setup_from_low_parking_pose"] = bool(initial[2, 3] < .774033)
            report["sample_wrist_z_floor_m"] = floor
            for a, b in zip(tr["points"], tr["points"][1:]):
                for f in np.linspace(0., 1., 5):
                    positions = (1-f)*np.array(a["positions"])+f*np.array(b["positions"])
                    if np.any(positions < self.bounds[arm][0]) or np.any(positions > self.bounds[arm][1]):
                        raise RuntimeError("Sample exceeds model joint limits")
                    sample = deepcopy(state)
                    updates = dict(zip(names, positions.tolist()))
                    sample["joint_state"]["position"] = [
                        updates.get(n, q) for n, q in zip(sample["joint_state"]["name"],
                                                        sample["joint_state"]["position"])]
                    matrix = fk(sample)
                    if matrix[2, 3] < floor:
                        raise RuntimeError("Cycle wrist sample falls below existing workcell height bound")
                    if arm == "right" and matrix[1, 3] < -.585775:
                        raise RuntimeError("Cycle right-wrist sample crosses the existing lateral bound")
                    if step["cartesian"]:
                        line = goal[:3, 3]-initial[:3, 3]
                        t = np.clip(np.dot(matrix[:3, 3]-initial[:3, 3], line) /
                                    max(np.dot(line, line), 1e-16), 0., 1.)
                        if np.linalg.norm(matrix[:3, 3]-initial[:3, 3]-t*line) > .002:
                            raise RuntimeError("Cartesian cycle path drift exceeds 2mm")
                    samples.append(positions)
            if self.namespace:
                # Preview client uses the same isolated service namespace.
                owner = self
                class NamespacedNode:
                    def create_client(self, kind, name):
                        return owner.node.create_client(kind, owner.namespace+name)
                    def destroy_client(self, client):
                        return owner.node.destroy_client(client)
                check_node = NamespacedNode()
                spin = lambda _, future, **kw: self.rclpy.spin_until_future_complete(
                    self.node, future, **kw)
            else:
                check_node, spin = self.node, self.rclpy.spin_until_future_complete
            validate_path_states(check_node, GetStateValidity, start, names, samples, spin,
                                 group_name=f"arm{arm}_group",
                                 record=lambda event: report.setdefault("service_events", []).append(event))
            report.update(endpoint_valid=True, position_error_m=position_error,
                          orientation_error_deg=float(np.degrees(orientation_error)),
                          sample_count=len(samples),
                          model_sha256=hashlib.sha256(Path(self.model).read_bytes()).hexdigest())
            save(output / "trajectory.json", trajectory)
            save(output / "endpoint_state.json", endpoint)
            return endpoint
        except Exception as error:
            report["error"] = str(error)
            raise
        finally:
            report["elapsed_s"] = time.monotonic()-begin
            save(output / "report.json", report)

    def close(self):
        self.node.destroy_node()
        if self.owns_ros:
            self.rclpy.shutdown()
