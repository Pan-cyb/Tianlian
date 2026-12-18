"""Serial, non-executing multi-stage planning with virtual joints and scoped payloads.

The arm action lease serializes access. Only this workpiece's dynamic objects are
temporarily changed; the original scene is restored even on failed/cancelled plans.
"""

import copy
import numpy as np
from scipy.spatial.transform import Rotation
from moveit_msgs.srv import GetPositionFK

from .cancellation import uncancelled
from .planning_scene import remove


class PlanningSandbox:
    def __init__(self, runtime):
        self.runtime = runtime
        self.motion = runtime.motion
        self.ids = set(runtime.ids().values())

    def __enter__(self):
        if getattr(self.motion, "planning_only", False):
            raise ValueError("nested planning sandbox")
        self.original_state = self.motion.state
        self.original_current = self.motion.current
        self.initial_state = copy.deepcopy(self.original_state())
        self.saved_scene = self.runtime.scene.read()
        if self.saved_scene.robot_state.attached_collision_objects:
            raise ValueError("planning preview requires an open, empty gripper")
        self.virtual_state = copy.deepcopy(self.initial_state)
        self.motion.planning_only = True
        self.motion.state = lambda: copy.deepcopy(self.virtual_state)
        self.motion.current = self.current
        return self

    def current(self, frame=None):
        request = GetPositionFK.Request()
        request.header.frame_id = self.runtime.base_frame
        request.fk_link_names = [frame or self.runtime.spec["tool_link"]]
        request.robot_state = self.virtual_state
        if not self.motion.fk_client.wait_for_service(timeout_sec=3):
            raise ValueError("FK unavailable during preflight")
        response = self.motion.wait(self.motion.fk_client.call_async(request), 5)
        if response.error_code.val != 1:
            raise ValueError("virtual FK failed")
        pose = response.pose_stamped[0].pose
        p, q = pose.position, pose.orientation
        result = np.eye(4)
        result[:3, 3] = np.array([p.x, p.y, p.z]) * 1000
        result[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        return result

    def advance(self, trajectory):
        if not trajectory.points:
            raise ValueError("empty virtual trajectory")
        q = dict(zip(self.virtual_state.joint_state.name, self.virtual_state.joint_state.position))
        q.update(zip(trajectory.joint_names, trajectory.points[-1].positions))
        self.virtual_state.joint_state.name = list(q)
        self.virtual_state.joint_state.position = list(q.values())

    def restore_scene(self):
        scene = self.runtime.scene
        current = scene.read()
        attached = []
        for item in current.robot_state.attached_collision_objects:
            if item.object.id not in self.ids:
                raise ValueError("unexpected payload appeared during planning; scene not cleared")
            item = copy.deepcopy(item)
            item.object.operation = item.object.REMOVE
            attached.append(item)
        if attached:
            scene.update(attached=attached)
        # MoveIt transfers a detached object into the world under its held ID.
        current = scene.read()
        saved = {obj.id: obj for obj in self.saved_scene.world.collision_objects if obj.id in self.ids}
        world = [remove(obj.id, self.runtime.base_frame) for obj in current.world.collision_objects
                 if obj.id in self.ids and obj.id not in saved]
        world.extend(copy.deepcopy(list(saved.values())))
        if world:
            scene.update(world)

    def reset(self):
        self.restore_scene()
        self.virtual_state = copy.deepcopy(self.initial_state)

    def clear_dynamic(self):
        dynamic = {self.runtime.ids()[role] for role in ("source", "held", "placed", "output")}
        objects = [remove(obj.id, self.runtime.base_frame)
                   for obj in self.runtime.scene.read().world.collision_objects if obj.id in dynamic]
        if objects:
            self.runtime.scene.update(objects)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            with uncancelled():
                self.restore_scene()
        finally:
            self.motion.state = self.original_state
            self.motion.current = self.original_current
            self.motion.planning_only = False
            self.motion.trajectory_scales.clear()
            self.motion.cartesian_plan_geometry.clear()
        actual = self.original_state().joint_state
        measured = dict(zip(actual.name, actual.position))
        if any(abs(measured[n] - v) > 0.005 for n, v in zip(
            self.initial_state.joint_state.name, self.initial_state.joint_state.position,
        )):
            raise ValueError("physical robot moved during planning; computed plan discarded")
