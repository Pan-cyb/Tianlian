"""Shared, collision-checked MoveIt planning/execution for either configured arm."""

import copy
import json
import threading
import time

import numpy as np
import rclpy.time
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from moveit_msgs.msg import (
    Constraints,
    JointConstraint,
    RobotState,
)
from moveit_msgs.srv import (
    GetCartesianPath,
    GetMotionPlan,
    GetPositionFK,
    GetPositionIK,
    GetStateValidity,
)
from rclpy.action import ActionClient
from rcl_interfaces.srv import GetParameters
from rclpy.callback_groups import ReentrantCallbackGroup
from rosidl_runtime_py.convert import message_to_ordereddict
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from .trajectory_policy import cartesian_speedup_factor
from .cancellation import current_cancelled, uncancelled


def trajectory_time_factor(planned_scale, requested_scale, multiplier=1.0, unload_speedup=1.0,
                           *, regrasp=False):
    lower, upper = (0.1, 10.0) if regrasp else (0.01, 1.0)
    if (
        isinstance(multiplier, bool)
        or not isinstance(multiplier, (int, float))
        or not np.isfinite(multiplier)
        or not 0.1 <= multiplier <= 3.0
    ):
        raise ValueError("trajectory speed multiplier must be finite and in [0.1,3]")
    if (
        isinstance(unload_speedup, bool)
        or not isinstance(unload_speedup, (int, float))
        or not np.isfinite(unload_speedup)
        or not 0 < unload_speedup <= 3.0
    ):
        raise ValueError("unload relative speedup must be finite and in (0,3]")
    if (
        isinstance(requested_scale, bool)
        or not isinstance(requested_scale, (int, float))
        or not np.isfinite(requested_scale)
        or not lower <= requested_scale <= upper
    ):
        raise ValueError(f"requested velocity scale must be finite and in [{lower:g},{upper:g}]")
    if (
        isinstance(planned_scale, bool)
        or not isinstance(planned_scale, (int, float))
        or not np.isfinite(planned_scale)
        or planned_scale <= 0
    ):
        raise ValueError("planned trajectory scale must be finite and positive")
    baseline = planned_scale / requested_scale
    return baseline / multiplier / unload_speedup


class MotionStateUncertain(RuntimeError):
    code = "CONTROL_STATE_UNKNOWN"


class IKUnavailable(ValueError):
    code = "NO_IK"


class GripperFeedbackError(ValueError):
    def __init__(self, opening, details):
        self.code = "GRIPPER_OPEN_NOT_CONFIRMED" if opening else "GRIPPER_CONTACT_NOT_CONFIRMED"
        self.details = details
        actual = details["samples"][-1]
        action = "OPEN" if opening else "CLOSE/CONTACT"
        super().__init__(
            f"gripper {action} not confirmed after {details['elapsed_s']:.2f}s: "
            f"target={details['target']}, position={actual['position']}, status={actual['status']}, "
            f"position_age_s={actual['position_age_s']}, status_age_s={actual['status_age_s']}; "
            f"expected {details['expected']}. No subsequent motion commanded."
        )


class JointTravelLimitExceeded(ValueError):
    """A feasible planner candidate exceeded the software joint-travel budget."""

    def __init__(self, names, travel):
        self.travel_deg = dict(zip(names, map(float, np.degrees(travel))))
        self.joint = names[int(np.argmax(travel))]
        super().__init__(
            f"trajectory winds a physical joint by >180deg: "
            f"{self.joint}={self.travel_deg[self.joint]:.2f}deg"
        )


class ArmMotion:
    def __init__(self, node, config, arm):
        self.arm = arm
        self.JOINTS = list(arm["joint_names"])
        self.group_name = arm["group_name"]
        self.other_prefix = arm["other_joint_prefix"]

        self.node = node
        self.cfg = config
        self.cb = ReentrantCallbackGroup()
        self.joints = None
        self.joint_received = 0
        self.grip_pos = None
        self.grip_status = None
        self.trajectory_scales = {}
        self.cartesian_plan_geometry = {}
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, node)
        self.subscriptions = [
            node.create_subscription(
                JointState, "/joint_states", self.joint_cb, 10, callback_group=self.cb
            )
        ]
        self.publisher = None
        if arm.get("gripper_prefix"):
            prefix = arm["gripper_prefix"]
            self.subscriptions.extend(
                [
                    node.create_subscription(
                        JointState,
                        prefix + "/current_pos",
                        lambda m: self.grip_cb(m, False),
                        10,
                        callback_group=self.cb,
                    ),
                    node.create_subscription(
                        JointState,
                        prefix + "/current_status",
                        lambda m: self.grip_cb(m, True),
                        10,
                        callback_group=self.cb,
                    ),
                ]
            )
            self.publisher = node.create_publisher(JointState, prefix + "/set_pos", 10)
        self.plan_client = node.create_client(
            GetMotionPlan, "/plan_kinematic_path", callback_group=self.cb
        )
        self.cart_client = node.create_client(
            GetCartesianPath, "/compute_cartesian_path", callback_group=self.cb
        )
        self.fk_client = node.create_client(GetPositionFK, "/compute_fk", callback_group=self.cb)
        self.ik_client = node.create_client(GetPositionIK, "/compute_ik", callback_group=self.cb)
        self.valid_client = node.create_client(
            GetStateValidity, "/check_state_validity", callback_group=self.cb
        )
        self.action = ActionClient(
            node, FollowJointTrajectory, arm["controller_action"], callback_group=self.cb
        )

    def motion_scales(self):
        if not getattr(self, "cfg", {}).get("execution", {}).get("trajectory_processing"):
            return dict(velocity_scale=.05, acceleration_scale=.05, jerk_scale=1.)
        from .trajectory_processing import motion_scales
        return motion_scales(self)

    def joint_cb(self, msg):
        self.joints = msg
        self.joint_received = time.monotonic()

    def grip_cb(self, msg, status):
        if not msg.position:
            return
        reading = (float(msg.position[0]), time.monotonic())
        if status:
            self.grip_status = reading
        else:
            self.grip_pos = reading

    @staticmethod
    def wait(future, timeout):
        done = threading.Event()
        future.add_done_callback(lambda _: done.set())
        deadline = time.monotonic() + timeout
        while not done.wait(0.02):
            if current_cancelled():
                raise InterruptedError("action canceled")
            if time.monotonic() > deadline:
                raise TimeoutError("ROS request timed out")
        return future.result()

    def state(self):
        if self.joints is None or time.monotonic() - self.joint_received > 0.5:
            raise ValueError("fresh real joint state required")
        if (
            len(self.joints.name) != len(self.joints.position)
            or len(set(self.joints.name)) != len(self.joints.name)
            or not np.isfinite(self.joints.position).all()
        ):
            raise ValueError("invalid joint feedback names or positions")
        if not {self.other_prefix + str(i) for i in range(1, 8)}.issubset(self.joints.name):
            raise ValueError("other arm joint feedback missing")
        if not set(self.JOINTS).issubset(self.joints.name):
            raise ValueError("configured joints missing")
        publishers = self.node.get_publishers_info_by_topic("/joint_states")
        if len(publishers) != 1 or publishers[0].node_name != "k1_moveit_server":
            raise ValueError("exactly one authoritative joint-state publisher required")
        state = RobotState()
        state.joint_state = copy.deepcopy(self.joints)
        state.is_diff = True  # preserve collision attachments in the planning scene
        return state

    def current(self, frame=None):
        tr = self.tf.lookup_transform(
            self.cfg["base_frame"], frame or self.cfg["tip_frame"], rclpy.time.Time()
        )
        age = self.node.get_clock().now().nanoseconds * 1e-9 - (
            tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
        )
        if not -0.05 <= age <= 0.5:
            raise ValueError("TF stale/future")
        t = tr.transform.translation
        q = tr.transform.rotation
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = np.array([t.x, t.y, t.z]) * 1000
        return T

    @staticmethod
    def pose(T):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, T[:3, 3] / 1000)
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(
            float, q
        )
        return pose

    def solve_ik(self, T):
        """Return admissible collision-aware IK branches without planning or moving."""
        if not hasattr(self, "left_joint_limits"):
            import xml.etree.ElementTree as ET

            client = self.node.create_client(
                GetParameters, "/robot_state_publisher/get_parameters", callback_group=self.cb
            )
            try:
                if not client.wait_for_service(timeout_sec=3):
                    raise ValueError("robot model unavailable")
                request = GetParameters.Request()
                request.names = ["robot_description"]
                value = self.wait(client.call_async(request), 8).values[0].string_value
                model = ET.fromstring(value)
                limits = {}
                for joint in model.findall("joint"):
                    name = joint.get("name")
                    limit = joint.find("limit")
                    if name in self.JOINTS and limit is not None:
                        limits[name] = (float(limit.get("lower")), float(limit.get("upper")))
                if set(limits) != set(self.JOINTS):
                    raise ValueError("arm joint model limits missing")
                self.left_joint_limits = limits
            finally:
                self.node.destroy_client(client)
        if not self.ik_client.wait_for_service(timeout_sec=2):
            raise ValueError("IK service missing")
        ik = GetPositionIK.Request()
        ik.ik_request.group_name = self.group_name
        ik.ik_request.ik_link_name = self.cfg["tip_frame"]
        ik.ik_request.robot_state = self.state()
        ik.ik_request.pose_stamped.header.frame_id = self.cfg["base_frame"]
        ik.ik_request.pose_stamped.pose = self.pose(T)
        ik.ik_request.avoid_collisions = True
        ik.ik_request.timeout.sec = 2
        feedback = self.state().joint_state
        measured = dict(zip(feedback.name, feedback.position))
        candidates = []
        # Search wrist/elbow redundancy without moving the robot. Reject IK
        # clamped at +/-360deg; wrapping a bounded physical joint is not a move.
        seed_patterns = [(0.0, 0.0, 0.0)]
        seed_patterns += [
            (elbow, wrist, roll)
            for elbow in (-0.8, 0.8)
            for wrist in (-1.2, 1.2)
            for roll in (-0.5, 0.5)
        ]
        responses = 0
        for elbow, wrist, roll in seed_patterns:
            seed = dict(measured)
            seed[self.JOINTS[2]] += elbow
            seed[self.JOINTS[5]] += wrist
            seed[self.JOINTS[4]] += roll
            ik.ik_request.robot_state = self.state()
            ik.ik_request.robot_state.joint_state.position = [
                float(np.clip(seed[n], -6.2, 6.2))
                for n in ik.ik_request.robot_state.joint_state.name
            ]
            ik.ik_request.timeout.sec = 0
            ik.ik_request.timeout.nanosec = 250000000
            future = self.ik_client.call_async(ik)
            try:
                solution = self.wait(future, 5)
            except TimeoutError:
                self.ik_client.remove_pending_request(future)
                self.node.get_logger().warning(
                    "IK seed response timed out; evaluating another seed without motion"
                )
                continue
            responses += 1
            if solution.error_code.val not in [1, -31, -12]:
                raise ValueError(f"IK request failed: MoveIt code={solution.error_code.val}")
            if solution.error_code.val != 1:
                continue
            proposed = dict(
                zip(solution.solution.joint_state.name, solution.solution.joint_state.position)
            )
            selected = {}
            feasible = True
            for name in self.JOINTS:
                alternatives = [proposed[name] + 2 * np.pi * k for k in (-1, 0, 1)]
                lower, upper = self.left_joint_limits[name]
                alternatives = [
                    v
                    for v in alternatives
                    if max(-2 * np.pi + 0.035, lower + 0.001)
                    <= v
                    <= min(2 * np.pi - 0.035, upper - 0.001)
                    and abs(v - measured[name]) <= np.pi
                ]
                if not alternatives:
                    feasible = False
                    break
                selected[name] = min(alternatives, key=lambda v: abs(v - measured[name]))
            if feasible:
                score = sum(abs(selected[n] - measured[n]) for n in self.JOINTS)
                candidates.append((score, selected))
        if not candidates:
            if not responses:
                raise TimeoutError("all IK seed requests timed out")
            raise IKUnavailable("no admissible IK branch under collision and physical joint limits")
        return sorted(candidates, key=lambda item: item[0])

    def plan_near_current(self, T, path_validator=None):
        """Plan to a collision-aware IK branch seeded from measured physical joints."""
        candidates = self.solve_ik(T)

        failures = []
        for _, values in sorted(candidates, key=lambda v: v[0]):
            request = GetMotionPlan.Request()
            r = request.motion_plan_request
            r.group_name = self.group_name
            r.start_state = self.state()
            r.allowed_planning_time = 8.0
            r.num_planning_attempts = 3
            r.max_velocity_scaling_factor = self.motion_scales()["velocity_scale"]
            r.max_acceleration_scaling_factor = self.motion_scales()["acceleration_scale"]
            goal = Constraints()
            for name in self.JOINTS:
                c = JointConstraint()
                c.joint_name = name
                c.position = float(values[name])
                c.tolerance_above = c.tolerance_below = 0.0005
                c.weight = 1.0
                goal.joint_constraints.append(c)
            r.goal_constraints = [goal]
            if not self.plan_client.wait_for_service(timeout_sec=2):
                raise ValueError("planning service missing")
            response = self.wait(self.plan_client.call_async(request), 15).motion_plan_response
            if response.error_code.val != 1:
                failures.append(str(response.error_code.val))
                continue
            trajectory = response.trajectory.joint_trajectory
            self.cartesian_plan_geometry.pop(id(trajectory), None)
            self.trajectory_scales[id(trajectory)] = self.motion_scales()["velocity_scale"]
            try:
                self.verify_general_path(trajectory, T)
                if path_validator is not None:
                    path_validator(trajectory)
            except ValueError as exc:
                failures.append(str(exc))
                continue
            return trajectory
        raise ValueError("no valid planned IK branch: " + str(failures))

    def verify_general_path(self, trajectory, target, collision_check=True):
        if not trajectory.points:
            raise ValueError("empty trajectory")
        if set(trajectory.joint_names) != set(self.JOINTS):
            raise ValueError("trajectory contains non-configured joints")
        if not self.valid_client.wait_for_service(timeout_sec=2):
            raise ValueError("state validity service missing")
        baseline = self.state()
        previous = None
        travel = np.zeros(7)
        start = dict(zip(baseline.joint_state.name, baseline.joint_state.position))
        first = dict(zip(trajectory.joint_names, trajectory.points[0].positions))
        if any(abs(first[n] - start[n]) > 0.02 for n in self.JOINTS):
            raise ValueError("physical starting joint branch mismatch")
        for point in trajectory.points:
            qpoint = np.asarray(point.positions)
            if not np.isfinite(qpoint).all():
                raise ValueError("nonfinite trajectory")
            if previous is not None:
                step = np.abs(qpoint - previous)
                travel += step
                if step.max() > 0.15:
                    raise ValueError("large adjacent physical joint change")
            previous = qpoint
            if travel.max() > np.pi:
                raise JointTravelLimitExceeded(trajectory.joint_names, travel)
            if np.any(np.abs(qpoint) > 2 * np.pi - 0.035):
                raise ValueError("trajectory enters soft-limit reserve")
            state = copy.deepcopy(baseline)
            q = dict(zip(state.joint_state.name, state.joint_state.position))
            q.update(zip(trajectory.joint_names, point.positions))
            state.joint_state.name = list(q)
            state.joint_state.position = list(q.values())
            if collision_check:
                req = GetStateValidity.Request()
                req.robot_state = state
                req.group_name = self.group_name
                if not self.wait(self.valid_client.call_async(req), 3).valid:
                    raise ValueError("retimed trajectory point is invalid/colliding")
        req = GetPositionFK.Request()
        req.header.frame_id = self.cfg["base_frame"]
        req.fk_link_names = [self.cfg["tip_frame"]]
        req.robot_state = state
        response = self.wait(self.fk_client.call_async(req), 3)
        if response.error_code.val != 1:
            raise ValueError("endpoint FK failed")
        pose = response.pose_stamped[0].pose
        xyz = np.array([pose.position.x, pose.position.y, pose.position.z]) * 1000
        R = Rotation.from_quat(
            [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        ).as_matrix()
        if (
            np.linalg.norm(xyz - target[:3, 3]) > 2
            or np.degrees(Rotation.from_matrix(R.T @ target[:3, :3]).magnitude()) > 1
        ):
            raise ValueError("planned endpoint does not match desired fingertip pose")

    def plan_joint_goal(self, values, path_validator=None):
        """Retry excessive joint travel and select the shortest verified candidate."""
        if set(values) != set(self.JOINTS):
            raise ValueError("expected exactly seven arm joint goals")
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError("nonfinite joint goal")
        baseline = self.state()
        seed = dict(zip(baseline.joint_state.name, baseline.joint_state.position))
        if any(abs(values[n] - seed[n]) > np.pi for n in self.JOINTS):
            raise ValueError("recorded return requires >180deg on a physical joint")
        policy = self.cfg["execution"].get("joint_goal_planning", {})
        if not isinstance(policy, dict) or set(policy) - {"max_attempts", "valid_candidates"}:
            raise ValueError("invalid joint_goal_planning policy")
        max_attempts = policy.get("max_attempts", 5)
        wanted = policy.get("valid_candidates", 3)
        if (
            type(max_attempts) is not int
            or not 1 <= max_attempts <= 8
            or type(wanted) is not int
            or not 1 <= wanted <= max_attempts
        ):
            raise ValueError("joint_goal_planning requires 1<=valid_candidates<=max_attempts<=8")
        request = GetMotionPlan.Request()
        r = request.motion_plan_request
        r.group_name = self.group_name
        r.start_state = baseline
        r.allowed_planning_time = 10.0
        r.num_planning_attempts = 3
        r.max_velocity_scaling_factor = self.motion_scales()["velocity_scale"]
        r.max_acceleration_scaling_factor = self.motion_scales()["acceleration_scale"]
        goal = Constraints()
        for name in self.JOINTS:
            c = JointConstraint()
            c.joint_name = name
            c.position = float(values[name])
            c.tolerance_above = c.tolerance_below = 0.0005
            c.weight = 1.0
            goal.joint_constraints.append(c)
        r.goal_constraints = [goal]
        if not self.plan_client.wait_for_service(timeout_sec=3):
            raise ValueError("planning unavailable")
        state = copy.deepcopy(baseline)
        q = dict(zip(state.joint_state.name, state.joint_state.position))
        q.update(values)
        state.joint_state.name = list(q)
        state.joint_state.position = list(q.values())
        fk = GetPositionFK.Request()
        fk.header.frame_id = self.cfg["base_frame"]
        fk.fk_link_names = [self.cfg["tip_frame"]]
        fk.robot_state = state
        if not self.fk_client.wait_for_service(timeout_sec=3):
            raise ValueError("FK service unavailable")
        result = self.wait(self.fk_client.call_async(fk), 5)
        if result.error_code.val != 1:
            raise ValueError("return goal FK failed")
        pose = result.pose_stamped[0].pose
        target = np.eye(4)
        target[:3, 3] = [pose.position.x * 1000, pose.position.y * 1000, pose.position.z * 1000]
        target[:3, :3] = Rotation.from_quat(
            [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
        ).as_matrix()
        candidates = []
        failures = []
        self.joint_goal_candidate_evaluations = []

        def unchanged_start():
            current = self.state().joint_state
            measured = dict(zip(current.name, current.position))
            if any(abs(measured[n] - seed[n]) > 0.02 for n in self.JOINTS):
                raise ValueError(
                    "robot moved during return candidate planning; replan from measured state"
                )

        for attempt in range(1, max_attempts + 1):
            unchanged_start()
            response = self.wait(self.plan_client.call_async(request), 20).motion_plan_response
            if response.error_code.val != 1:
                reason = f"MoveIt code={response.error_code.val}"
                failures.append(reason)
                self.joint_goal_candidate_evaluations.append(
                    dict(attempt=attempt, status="planning_failed", reason=reason))
                continue
            trajectory = response.trajectory.joint_trajectory
            try:
                self.verify_general_path(trajectory, target)
            except JointTravelLimitExceeded as exc:
                failures.append(str(exc))
                self.joint_goal_candidate_evaluations.append(dict(
                    attempt=attempt, status="travel_rejected", joint=exc.joint,
                    travel_deg=exc.travel_deg, reason=str(exc),
                ))
                continue
            # Other safety failures and caller-specific validators still abort immediately.
            if path_validator is not None:
                path_validator(trajectory)
            points = np.asarray([p.positions for p in trajectory.points], float)
            travel = np.abs(np.diff(points, axis=0)).sum(axis=0)
            score = (float(travel.sum()), float(travel.max()))
            candidates.append((score, attempt, trajectory))
            self.joint_goal_candidate_evaluations.append(dict(
                attempt=attempt, status="verified", total_travel_deg=float(np.degrees(score[0])),
                travel_deg=dict(zip(trajectory.joint_names, map(float, np.degrees(travel)))),
            ))
            if len(candidates) >= wanted:
                break
        if not candidates:
            raise ValueError(
                f"no verified return path after {max_attempts} attempts: " + "; ".join(failures)
            )
        score, chosen, trajectory = min(candidates, key=lambda candidate: candidate[0])
        unchanged_start()
        # Refresh collision and physical-state checks before returning the selected plan.
        self.verify_general_path(trajectory, target)
        if path_validator is not None:
            path_validator(trajectory)
        self.cartesian_plan_geometry.pop(id(trajectory), None)
        self.trajectory_scales[id(trajectory)] = self.motion_scales()["velocity_scale"]
        if not getattr(self, "planning_only", False):
            print(
                "JOINT_GOAL_SELECTED",
                json.dumps(
                    dict(
                        attempt=chosen,
                        attempts=attempt,
                        valid_candidates=len(candidates),
                        total_travel_deg=float(np.degrees(score[0])),
                        max_joint_travel_deg=float(np.degrees(score[1])),
                    )
                ),
                flush=True,
            )
        return trajectory, target

    def joint_linear(self, values, path_validator=None):
        """Plan a straight joint-space line to `values` without winding the wrist.

        This is deliberately not a MoveIt candidate search: every joint moves
        monotonically (no reversal), so the tool cannot swing out and back. Each
        sample is collision-checked in MoveIt, and the samples are then timed so the
        tool never rotates faster than the wrist ceiling; if the configured joint
        speed would exceed it, the move is stretched in time instead of rejected,
        unless the winding is so large that no sane timing helps. Sampling step,
        joint speed and rate ceiling come from execution.joint_linear_* settings.
        """
        if set(values) != set(self.JOINTS):
            raise ValueError("expected exactly seven arm joint goals")
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError("nonfinite joint goal")
        execution = self.cfg["execution"]
        sample_step = float(execution.get("joint_linear_sample_rad", 0.02))
        joint_speed = float(execution.get("joint_linear_speed_rad_s", 0.1))
        wrist_rate = float(execution.get("joint_linear_max_wrist_rate_deg_s", 10.0))
        if not 0 < sample_step <= 0.05 or not 0.01 <= joint_speed <= 1.0 or wrist_rate <= 0:
            raise ValueError("invalid joint_linear sampling/speed policy")
        baseline = self.state()
        measured = dict(zip(baseline.joint_state.name, baseline.joint_state.position))
        start = np.array([measured[name] for name in self.JOINTS])
        goal = np.array([values[name] for name in self.JOINTS])
        delta = goal - start
        travel = float(np.abs(delta).max())
        if not np.isfinite(travel) or travel < 1e-4:
            raise ValueError("joint_linear needs a measurable joint travel")
        if travel > np.pi:
            raise ValueError("joint_linear exceeds 180deg on a physical joint")
        count = max(1, int(np.ceil(travel / sample_step)))
        nominal_step_time = travel / count / joint_speed
        if not self.valid_client.wait_for_service(timeout_sec=3):
            raise ValueError("state validity service missing")
        if not self.fk_client.wait_for_service(timeout_sec=3):
            raise ValueError("FK service unavailable")
        samples = []
        rotations = []
        positions = []
        for index in range(count + 1):
            q = start + delta * index / count
            state = copy.deepcopy(baseline)
            table = dict(zip(state.joint_state.name, state.joint_state.position))
            table.update(zip(self.JOINTS, q))
            state.joint_state.name = list(table)
            state.joint_state.position = list(table.values())
            request = GetStateValidity.Request()
            request.robot_state = state
            request.group_name = self.group_name
            if not self.wait(self.valid_client.call_async(request), 3).valid:
                raise ValueError(f"joint_linear sample {index} is invalid/colliding")
            fk = GetPositionFK.Request()
            fk.header.frame_id = self.cfg["base_frame"]
            fk.fk_link_names = [self.cfg["tip_frame"]]
            fk.robot_state = copy.deepcopy(state)
            response = self.wait(self.fk_client.call_async(fk), 3)
            if response.error_code.val != 1:
                raise ValueError("joint_linear FK audit failed")
            pose = response.pose_stamped[0].pose
            rotation = Rotation.from_quat(
                [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]
            ).as_matrix()
            samples.append(q)
            rotations.append(rotation)
            positions.append([pose.position.x, pose.position.y, pose.position.z])
        turn = max(
            [
                np.degrees(Rotation.from_matrix(before.T @ after).magnitude())
                for before, after in zip(rotations, rotations[1:])
            ]
            or [0.0]
        )
        step_time = max(nominal_step_time, turn / wrist_rate)
        if step_time > 4 * nominal_step_time:
            raise ValueError(
                f"joint_linear turns the tool {turn / nominal_step_time:.1f}deg/s at "
                f"{joint_speed:g}rad/s (> {wrist_rate:g}deg/s); the wrist would wind "
                "the attached cabling"
            )
        velocity = delta / count / step_time
        trajectory = JointTrajectory()
        trajectory.joint_names = list(self.JOINTS)
        for index, q in enumerate(samples):
            point = JointTrajectoryPoint()
            point.positions = [float(v) for v in q]
            point.velocities = [float(v) for v in velocity]
            point.accelerations = [0.0] * len(self.JOINTS)
            seconds = index * step_time
            point.time_from_start = Duration(
                sec=int(seconds), nanosec=int(round((seconds - int(seconds)) * 1e9))
            )
            trajectory.points.append(point)
        target = np.eye(4)
        target[:3, :3] = rotations[-1]
        target[:3, 3] = np.array(positions[-1], float) * 1000
        if path_validator is not None:
            path_validator(trajectory)
        self.cartesian_plan_geometry.pop(id(trajectory), None)
        # Timing is literal here: registering the requested scale keeps the time factor at 1.
        self.trajectory_scales[id(trajectory)] = float(execution["velocity_scale"])
        return trajectory, target

    def audit_pose_path(self, trajectory, guard):
        """FK-check interpolated physical joint samples without moving the robot."""
        if not self.fk_client.wait_for_service(timeout_sec=3):
            raise ValueError("FK audit service missing")
        baseline = self.state()
        points = np.asarray([p.positions for p in trajectory.points], float)
        if len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("invalid path for geometry audit")
        samples = [points[0]]
        for left, right in zip(points, points[1:]):
            count = max(1, int(np.ceil(np.max(np.abs(right - left)) / 0.02)))
            samples.extend(left + (right - left) * i / count for i in range(1, count + 1))
        results = []
        for qpoint in samples:
            req = GetPositionFK.Request()
            req.header.frame_id = self.cfg["base_frame"]
            req.fk_link_names = [self.cfg["tip_frame"]]
            req.robot_state = copy.deepcopy(baseline)
            q = dict(zip(req.robot_state.joint_state.name, req.robot_state.joint_state.position))
            q.update(zip(trajectory.joint_names, qpoint))
            req.robot_state.joint_state.name = list(q)
            req.robot_state.joint_state.position = list(q.values())
            response = self.wait(self.fk_client.call_async(req), 3)
            if response.error_code.val != 1:
                raise ValueError("direct-path FK audit failed")
            p = response.pose_stamped[0].pose
            T = np.eye(4)
            T[:3, 3] = np.array([p.position.x, p.position.y, p.position.z]) * 1000
            T[:3, :3] = Rotation.from_quat(
                [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
            ).as_matrix()
            results.append(guard(T))
        return dict(
            sample_count=len(samples),
            joint_interpolation_step_rad=0.02,
            minimum_payload_bottom_z_mm=min(
                (r["payload_bottom_z_mm"] for r in results if "payload_bottom_z_mm" in r),
                default=None,
            ),
        )

    def cartesian(self, T, link=None):
        if not self.cart_client.wait_for_service(timeout_sec=2):
            raise ValueError("MoveIt /compute_cartesian_path unavailable")
        r = GetCartesianPath.Request()
        r.header.frame_id = self.cfg["base_frame"]
        r.group_name = self.group_name
        r.link_name = link or self.cfg["tip_frame"]
        r.start_state = self.state()
        r.waypoints = [self.pose(T)]
        # jump_threshold is a relative factor, not radians. Use explicit
        # adjacent-joint checks below instead of a factor <1 truncating all paths.
        r.max_step = 0.002
        r.jump_threshold = 0.0
        r.avoid_collisions = True
        # Enforce absolute jumps inside MoveIt BEFORE its time parameterization;
        # retiming can otherwise spread a 2pi discontinuity over many small steps.
        r.revolute_jump_threshold = 0.15
        r.prismatic_jump_threshold = 0.002
        start = self.current(r.link_name)
        response = self.wait(self.cart_client.call_async(r), 15)
        if response.error_code.val != 1 or response.fraction < 0.999999:
            raise ValueError(
                f"Cartesian path incomplete: fraction={response.fraction:.6f}, error={response.error_code.val}"
            )
        trajectory = response.solution.joint_trajectory
        for a, b in zip(trajectory.points, trajectory.points[1:]):
            if max(abs(x - y) for x, y in zip(a.positions, b.positions)) > 0.2:
                raise ValueError("Cartesian trajectory has an absolute joint jump >0.2rad")
        self.cartesian_plan_geometry.pop(id(trajectory), None)
        self.trajectory_scales[id(trajectory)] = 1.0
        self.verify_general_path(trajectory, T)
        self.verify_cartesian_geometry(trajectory, start, T, r.link_name)
        self.cartesian_plan_geometry[id(trajectory)] = (start.copy(), T.copy(), r.link_name)
        return trajectory

    def verify_cartesian_geometry(self, trajectory, start, target, link):
        if not self.fk_client.wait_for_service(timeout_sec=2):
            raise ValueError("FK verification service missing")
        baseline = self.state()
        a = start[:3, 3]
        direction = target[:3, 3] - a
        length = np.linalg.norm(direction)
        last_progress = -0.001
        expected_start = dict(zip(baseline.joint_state.name, baseline.joint_state.position))
        if not trajectory.points:
            raise ValueError("empty path")
        first = dict(zip(trajectory.joint_names, trajectory.points[0].positions))
        if any(abs(first[n] - expected_start[n]) > 0.02 for n in self.JOINTS):
            raise ValueError("trajectory starts in a different physical joint-angle branch")
        for index, point in enumerate(trajectory.points):
            req = GetPositionFK.Request()
            req.header.frame_id = self.cfg["base_frame"]
            req.fk_link_names = [link]
            req.robot_state = copy.deepcopy(baseline)
            q = dict(zip(req.robot_state.joint_state.name, req.robot_state.joint_state.position))
            q.update(zip(trajectory.joint_names, point.positions))
            req.robot_state.joint_state.name = list(q)
            req.robot_state.joint_state.position = list(q.values())
            response = self.wait(self.fk_client.call_async(req), 3)
            if response.error_code.val != 1:
                raise ValueError("path FK verification failed")
            p = response.pose_stamped[0].pose
            t = np.array([p.position.x, p.position.y, p.position.z]) * 1000
            if length > 0.001:
                progress = float((t - a) @ direction / length**2)
                distance = np.linalg.norm(t - (a + np.clip(progress, 0, 1) * direction))
                if progress < last_progress - 0.01 or not -0.01 <= progress <= 1.01 or distance > 2:
                    raise ValueError(
                        f"FK rejects nonstraight/backtracking Cartesian point {index}: deviation={distance:.2f}mm"
                    )
                last_progress = progress
            elif np.linalg.norm(t - a) > 2:
                raise ValueError("unexpected translation during orientation change")
            rot = Rotation.from_quat(
                [p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]
            ).as_matrix()
            # This validator is for fixed-orientation Cartesian approach/retract.
            angle = np.degrees(Rotation.from_matrix(start[:3, :3].T @ rot).magnitude())
            if angle > 1:
                raise ValueError(f"Cartesian orientation deviates at point {index}: {angle:.2f}deg")
        if np.linalg.norm(t - target[:3, 3]) > 2:
            raise ValueError("Cartesian endpoint position not reached in FK")

    @staticmethod
    def save_plan(trajectory, path):
        path.write_text(json.dumps(message_to_ordereddict(trajectory), indent=2))

    def execute(
        self,
        trajectory,
        target,
        link=None,
        workspace_check=True,
        speedup=1.0,
        held_check=None,
        pose_guard=None,
        speedup_direction="down",
        on_motion_start=None,
    ):
        if getattr(self, "planning_only", False):
            raise ValueError("physical execution forbidden during planning preview")
        if workspace_check:
            bounds = np.asarray(self.cfg["execution"]["workspace_base_mm"], float)
            if bounds.shape != (2, 3) or not np.all(
                (target[:3, 3] >= bounds[0]) & (target[:3, 3] <= bounds[1])
            ):
                raise ValueError("target outside configured workspace")
        if set(trajectory.joint_names) != set(self.JOINTS):
            raise ValueError("trajectory is not configured-arm-only")
        if len(trajectory.points) < 2:
            raise ValueError("trajectory has too few points")
        processing = self.cfg["execution"].get("trajectory_processing")
        native = bool(processing and processing["mode"] == "totg_ruckig")
        def validate_fields(message, check_timing=True):
            if len(message.joint_names) != 7 or len(set(message.joint_names)) != 7:
                raise ValueError("trajectory requires seven unique joint names")
            previous = -1
            for point in message.points:
                for field in (point.positions, point.velocities, point.accelerations, point.effort):
                    if len(field) not in (0, 7) or not all(np.isfinite(x) for x in field):
                        raise ValueError("invalid trajectory field dimensions/nonfinite values")
                if len(point.positions) != 7 or (point.accelerations and not point.velocities):
                    raise ValueError("trajectory needs positions and velocity before acceleration")
                duration = point.time_from_start
                ns = duration.sec * 1000000000 + duration.nanosec
                if check_timing and (duration.sec < 0 or not 0 <= duration.nanosec < 1000000000 or ns <= previous):
                    raise ValueError("invalid trajectory timestamp after scaling")
                previous = ns
            if check_timing and (message.points[0].time_from_start.sec or message.points[0].time_from_start.nanosec):
                raise ValueError("trajectory must start at zero")

        validate_fields(trajectory, check_timing=not native)
        measured = dict(zip(self.state().joint_state.name, self.state().joint_state.position))
        errors = [
            abs(p - measured[n])
            for n, p in zip(trajectory.joint_names, trajectory.points[0].positions)
        ]
        if max(errors) > self.cfg["execution"]["joint_start_tolerance_rad"]:
            raise ValueError("robot moved since planning")
        times = [
            p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in trajectory.points
        ]
        if not native and (times[0] < 0 or not all(b > a for a, b in zip(times, times[1:]))):
            raise ValueError("trajectory timing invalid; do not execute unretimed Cartesian path")
        if not self.action.wait_for_server(timeout_sec=2):
            raise ValueError("arm trajectory execution action unavailable")
        if current_cancelled():
            raise InterruptedError("action canceled")
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = copy.deepcopy(trajectory)
        # Preserve collision-checked samples and uniformly scale trajectory timing.
        multiplier = self.cfg["execution"].get("trajectory_speed_multiplier", 1.0)
        unload_speedup = self.cfg["execution"].get("unload_stage_speedup", 1.0)
        factor = 1.0 if native else trajectory_time_factor(
            self.trajectory_scales.get(id(trajectory), 1.0),
            self.cfg["execution"]["velocity_scale"],
            multiplier,
            unload_speedup,
            regrasp=self.cfg["execution"].get("regrasp_velocity_scale", False),
        )
        factor = 1.0 if native else cartesian_speedup_factor(
            factor, speedup, self.cartesian_plan_geometry.get(id(trajectory)), speedup_direction
        )
        if processing:
            # New path never compresses optimized timestamps. Legacy fallback may
            # only stretch time, and must pass the same final spline checks.
            factor = 1.0 if native else max(1.0, factor)
        if held_check is not None:
            held_check()
        if pose_guard is not None:
            pose_guard(self.current(link))
        if not native:
            print(
                "TRAJECTORY_TIMING",
                json.dumps(
                    dict(
                        speed_multiplier=multiplier * speedup * unload_speedup,
                        unload_relative_speedup=unload_speedup,
                        stage_speed_multiplier=multiplier,
                        additional_segment_speedup=speedup,
                        speedup_direction=speedup_direction,
                        additional_descent_speedup=speedup if speedup_direction == "down" else 1.0,
                        additional_lift_speedup=speedup if speedup_direction == "up" else 1.0,
                        original_plan_duration_s=times[-1],
                        sent_duration_s=times[-1] * factor,
                        baseline_sent_duration_s=times[-1]
                        * factor
                        * multiplier
                        * speedup
                        * unload_speedup,
                    )
                ),
                flush=True,
            )
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("invalid trajectory time factor")
        for point in goal.trajectory.points:
            t = (point.time_from_start.sec + point.time_from_start.nanosec * 1e-9) * factor
            ns = round(t * 1e9)
            point.time_from_start.sec = ns // 1000000000
            point.time_from_start.nanosec = ns % 1000000000
            point.velocities = [v / factor for v in point.velocities]
            point.accelerations = [a / factor**2 for a in point.accelerations]
        if processing:
            from .trajectory_processing import prepare
            geometry = self.cartesian_plan_geometry.get(id(trajectory))
            final = prepare(self, goal.trajectory if not native else trajectory)
            validate_fields(final)
            self.verify_general_path(final, target, collision_check=False)
            if geometry is not None:
                self.verify_cartesian_geometry(final, *geometry)
                self.cartesian_plan_geometry[id(final)] = copy.deepcopy(geometry)
            if pose_guard is not None:
                self.audit_pose_path(final, pose_guard)
            self.trajectory_scales[id(final)] = self.motion_scales()["velocity_scale"]
            trajectory = final
            goal.trajectory = final
            times = [p.time_from_start.sec + p.time_from_start.nanosec*1e-9 for p in final.points]
            factor = 1.0
        validate_fields(goal.trajectory)
        # The controller's global speed ratio also stretches physical duration.
        # Read the execution session's declared startup value without a second SDK login.
        speed_client = self.node.create_client(
            GetParameters, "/k1_moveit_server/get_parameters", callback_group=self.cb
        )
        try:
            if not speed_client.wait_for_service(timeout_sec=3):
                raise ValueError("execution speed ratio unavailable")
            request = GetParameters.Request()
            request.names = ["controller_speed_ratio"] + (["trajectory_interpolation_method"] if processing else [])
            values = self.wait(speed_client.call_async(request), 5).values
            if len(values) != (2 if processing else 1) or values[0].type != 3:
                raise ValueError("execution speed ratio missing")
            if processing and values[1].string_value != "spline":
                raise ValueError("new motion policy requires the spline-capable execution binary and spline mode")
            speed_ratio = values[0].double_value
            if not 0 < speed_ratio <= 1:
                raise ValueError("invalid execution speed ratio")
        finally:
            self.node.destroy_client(speed_client)
        if processing:
            if getattr(self, "final_contact_audit", None):
                self.final_contact_audit(goal.trajectory)
            self.last_sent_trajectory = copy.deepcopy(goal.trajectory)
            self.optimization_records[id(self.last_sent_trajectory)] = copy.deepcopy(self.optimization_records[id(trajectory)])
            self.trajectory_scales[id(self.last_sent_trajectory)] = self.motion_scales()["velocity_scale"]
            if id(trajectory) in self.cartesian_plan_geometry:
                self.cartesian_plan_geometry[id(self.last_sent_trajectory)] = copy.deepcopy(self.cartesian_plan_geometry[id(trajectory)])
            if getattr(self, "sent_trajectory_sink", None):
                self.sent_trajectory_sink(goal.trajectory)
        if current_cancelled():
            raise InterruptedError("action canceled before final trajectory send")
        if processing:
            physical = self.state().joint_state
            current = dict(zip(physical.name, physical.position))
            if any(abs(current[n]-v)>self.cfg["execution"]["joint_start_tolerance_rad"]
                   for n,v in zip(goal.trajectory.joint_names,goal.trajectory.points[0].positions)):
                raise ValueError("robot moved during trajectory optimization")
            if any(abs(current[n]-value)>self.cfg["execution"]["joint_start_tolerance_rad"]
                   for n,value in measured.items() if n.startswith(self.other_prefix)):
                raise ValueError("other arm moved during trajectory optimization")
            if held_check is not None:
                held_check()
            if pose_guard is not None:
                pose_guard(self.current(link))
        acceptance = self.action.send_goal_async(goal)
        try:
            with uncancelled():
                handle = self.wait(acceptance, 5)
        except TimeoutError as error:
            acceptance.add_done_callback(
                lambda future: (
                    future.result().cancel_goal_async()
                    if future.result() and future.result().accepted
                    else None
                )
            )
            raise MotionStateUncertain(
                "trajectory acceptance timed out; late acceptance will be canceled"
            ) from error
        if not handle.accepted:
            raise ValueError("arm trajectory rejected")
        if on_motion_start is not None:
            try:
                # 控制器已接受轨迹、即将按 time_from_start 开始运动。需要跟着运动
                # 一起启动的副作用（如电批）必须在这里做，而不是在规划阶段：
                # 提前启动会让执行器在静止等待期间空转。
                on_motion_start()
            except BaseException:
                # 启动失败就不要让这条轨迹继续走，避免“没转但已经压下”。
                handle.cancel_goal_async()
                raise
        future = handle.get_result_async()
        reference = np.array([p.positions for p in trajectory.points], float)
        segments = reference[1:] - reference[:-1]
        denom = np.sum(segments**2, axis=1)
        cartesian_geometry = self.cartesian_plan_geometry.get(id(trajectory))
        other_start = {n: v for n, v in measured.items() if n.startswith(self.other_prefix)}
        deadline = time.monotonic() + times[-1] * factor / speed_ratio + 60
        try:
            while not future.done():
                if current_cancelled():
                    raise InterruptedError("action canceled")
                if held_check is not None:
                    held_check()
                if pose_guard is not None:
                    pose_guard(self.current(link))
                if time.monotonic() > deadline:
                    raise TimeoutError("trajectory execution deadline exceeded")
                state = self.state().joint_state
                actual_joints = dict(zip(state.name, state.position))
                actual = np.array([actual_joints[n] for n in trajectory.joint_names])
                u = np.divide(
                    np.sum((actual - reference[:-1]) * segments, axis=1),
                    denom,
                    out=np.zeros(len(denom)),
                    where=denom > 1e-12,
                )
                closest = reference[:-1] + np.clip(u, 0, 1)[:, None] * segments
                deviation = float(np.min(np.max(np.abs(closest - actual), axis=1)))
                if cartesian_geometry is not None:
                    start_tip, end_tip, guard_link = cartesian_geometry
                    position = self.current(guard_link)[:3, 3]
                    line = end_tip[:3, 3] - start_tip[:3, 3]
                    length = float(np.linalg.norm(line))
                    if length > 0.001:
                        progress = float((position - start_tip[:3, 3]) @ line / length)
                        nearest = start_tip[:3, 3] + np.clip(progress, 0, length) * line / length
                        lateral = float(np.linalg.norm(position - nearest))
                        if progress < -2 or progress > length + 1 or lateral > 3:
                            raise ValueError(
                                f"live Cartesian boundary exceeded: progress={progress:.2f}/{length:.2f}mm lateral={lateral:.2f}mm tip_z={position[2]:.2f}mm"
                            )
                if deviation > 0.08:
                    raise ValueError(f"actual joint path diverged by {deviation:.3f}rad")
                if any(abs(actual_joints[n] - v) > 0.02 for n, v in other_start.items()):
                    raise ValueError("other arm moved unexpectedly")
                time.sleep(0.05)
            response = future.result()
        except BaseException as error:
            try:
                with uncancelled():
                    self.wait(handle.cancel_goal_async(), 3)
                    self.wait(future, 5)
            except BaseException as cancel_error:
                raise MotionStateUncertain(
                    f"{error}; trajectory cancellation not confirmed: {cancel_error}"
                ) from error
            raise
        if response.status != 4 or response.result.error_code != 0:
            raise ValueError("arm trajectory did not succeed: " + response.result.error_string)
        actual = self.current(link)
        if held_check is not None:
            held_check()
        if pose_guard is not None:
            pose_guard(actual)
        pos = np.linalg.norm(actual[:3, 3] - target[:3, 3])
        angle = np.degrees(Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude())
        if (
            pos > self.cfg["execution"]["position_tolerance_mm"]
            or angle > self.cfg["execution"]["orientation_tolerance_deg"]
        ):
            raise ValueError(f"endpoint feedback error {pos:.2f}mm/{angle:.2f}deg")

    def gripper(self, opening):
        if getattr(self, "planning_only", False):
            raise ValueError("gripper command forbidden during planning preview")
        e = self.cfg["execution"]
        value = e["gripper_open"] if opening else e["gripper_close"]
        if value is None or not 0 <= value <= 1000:
            raise ValueError("invalid gripper target")
        if self.publisher is None:
            raise ValueError("arm has no configured gripper")
        if self.publisher.get_subscription_count() != 1:
            raise ValueError("expected exactly one gripper driver subscriber")
        now = time.monotonic()
        self.last_gripper_command = dict(
            action="open" if opening else "close", target=float(value),
            issued_at_unix_s=time.time(), command_sent=False, samples=[],
            expected=(
                f"position>={e['gripper_open_feedback_min']} and status=1"
                if opening else
                f"position in {e['gripper_contact_feedback_range']} and "
                f"status in {e['gripper_contact_status_values']}"
            ),
        )

        def sample(force=False):
            instant = time.monotonic()
            row = dict(
                elapsed_s=round(instant - now, 4),
                position=self.grip_pos[0] if self.grip_pos else None,
                status=self.grip_status[0] if self.grip_status else None,
                position_age_s=round(instant - self.grip_pos[1], 4) if self.grip_pos else None,
                status_age_s=round(instant - self.grip_status[1], 4) if self.grip_status else None,
            )
            samples = self.last_gripper_command["samples"]
            if force or not samples or (
                row["position"] != samples[-1]["position"]
                or row["status"] != samples[-1]["status"]
                or row["elapsed_s"] - samples[-1]["elapsed_s"] >= 0.5
            ):
                samples.append(row)
            return row

        sample()
        if (
            opening
            and self.grip_pos
            and self.grip_status
            and self.grip_pos[0] >= e["gripper_open_feedback_min"]
            and self.grip_status[0] == 1
            and 0 <= now - min(self.grip_pos[1], self.grip_status[1]) < 0.3
        ):
            self.last_gripper_command.update(outcome="already_open", elapsed_s=0.0)
            return  # Already open: do not issue or wait for a redundant command.
        sent = time.monotonic()
        msg = JointState()
        msg.position = [float(value)]
        self.publisher.publish(msg)
        self.last_gripper_command["command_sent"] = True
        # Wait only for actual post-command opening/contact, without fixed dwell.
        deadline = sent + 12
        stable = 0
        while time.monotonic() < deadline:
            if current_cancelled():
                raise InterruptedError("action canceled")
            time.sleep(0.05)
            latest = sample()
            if (
                not self.grip_pos
                or self.grip_pos[1] < sent
                or time.monotonic() - self.grip_pos[1] > 0.3
            ):
                continue
            if opening:
                ok = (
                    self.grip_pos[0] >= e["gripper_open_feedback_min"]
                    and self.grip_status is not None
                    and self.grip_status[1] >= sent
                    and time.monotonic() - self.grip_status[1] < 0.3
                    and self.grip_status[0] == 1
                )
            else:
                lo, hi = e["gripper_contact_feedback_range"]
                ok = (
                    lo <= self.grip_pos[0] <= hi
                    and self.grip_status is not None
                    and self.grip_status[1] >= sent
                    and time.monotonic() - self.grip_status[1] < 0.3
                    and self.grip_status[0] in e["gripper_contact_status_values"]
                )
            stable = stable + 1 if ok else 0
            if stable >= 1:
                sample(force=True)
                self.last_gripper_command.update(
                    outcome="confirmed", elapsed_s=latest["elapsed_s"],
                )
                return
        self.last_gripper_command.update(outcome="timeout", elapsed_s=time.monotonic() - sent)
        sample(force=True)
        raise GripperFeedbackError(opening, self.last_gripper_command)

    def close(self):
        for subscription in self.subscriptions:
            self.node.destroy_subscription(subscription)
        for client in (
            self.plan_client,
            self.cart_client,
            self.fk_client,
            self.ik_client,
            self.valid_client,
        ):
            self.node.destroy_client(client)
        if self.publisher is not None:
            self.node.destroy_publisher(self.publisher)
        self.action.destroy()
        self.listener.unregister()
