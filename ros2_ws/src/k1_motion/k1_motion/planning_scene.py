"""Planning-scene boxes, checked STL meshes and attachment lifecycle."""

from copy import deepcopy
import hashlib
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
import rclpy.time
from rclpy.duration import Duration
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import Point
from moveit_msgs.msg import (
    AttachedCollisionObject,
    CollisionObject,
    PlanningSceneComponents,
)
from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive
from rcl_interfaces.srv import GetParameters

from .arm_motion import ArmMotion


def pose_matrix(pose):
    matrix = np.eye(4)
    q = pose.orientation
    matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    p = pose.position
    matrix[:3, 3] = np.array([p.x, p.y, p.z]) * 1000
    return matrix


def primitive_matrix(item):
    """MoveIt may normalize geometry into object.pose plus a local primitive pose."""
    if len(item.primitive_poses) != 1:
        raise ValueError("expected exactly one primitive pose")
    local = pose_matrix(item.primitive_poses[0])
    return pose_matrix(item.pose) @ local if hasattr(item, "pose") else local


def box(name, pose, size_mm, frame):
    item = CollisionObject()
    item.id = name
    item.header.frame_id = frame
    item.primitives = [
        SolidPrimitive(type=SolidPrimitive.BOX, dimensions=(np.array(size_mm) / 1000).tolist())
    ]
    item.primitive_poses = [ArmMotion.pose(pose)]
    item.operation = CollisionObject.ADD
    return item


def remove(name, frame):
    item = CollisionObject()
    item.id = name
    item.header.frame_id = frame
    item.operation = CollisionObject.REMOVE
    return item


class SceneClient:
    def __init__(self, node, motion, frame):
        self.motion = motion
        self.frame = frame
        self.query = node.create_client(
            GetPlanningScene, "/get_planning_scene", callback_group=motion.cb
        )
        self.apply = node.create_client(
            ApplyPlanningScene, "/apply_planning_scene", callback_group=motion.cb
        )
        self.model_client = node.create_client(
            GetParameters, "/robot_state_publisher/get_parameters", callback_group=motion.cb
        )
        self.model_links = None

    def link_names(self):
        if self.model_links is None:
            if not self.model_client.wait_for_service(timeout_sec=3):
                raise ValueError("robot_description parameter service unavailable")
            request = GetParameters.Request()
            request.names = ["robot_description"]
            values = self.motion.wait(self.model_client.call_async(request), 5).values
            if len(values) != 1 or not values[0].string_value:
                raise ValueError("robot_description missing")
            model = ET.fromstring(values[0].string_value)
            self.model_links = {link.get("name") for link in model.findall("link")}
        return self.model_links

    def read(self):
        if not self.query.wait_for_service(timeout_sec=3):
            raise ValueError("MoveIt planning-scene query unavailable")
        request = GetPlanningScene.Request()
        request.components.components = (
            PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
            | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        )
        return self.motion.wait(self.query.call_async(request), 5).scene

    def update(self, world=(), attached=()):
        if not self.apply.wait_for_service(timeout_sec=3):
            raise ValueError("MoveIt planning-scene apply unavailable")
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = True
        request.scene.robot_state.is_diff = True
        request.scene.world.collision_objects = list(world)
        request.scene.robot_state.attached_collision_objects = list(attached)
        if not self.motion.wait(self.apply.call_async(request), 5).success:
            raise ValueError("MoveIt rejected planning-scene update")

    def body_pose(self, item, frame=None):
        target_frame = frame or self.frame
        body = primitive_matrix(item)
        if item.header.frame_id != target_frame:
            tr = self.motion.tf.lookup_transform(
                target_frame, item.header.frame_id, rclpy.time.Time(),
                timeout=Duration(seconds=2),
            ).transform
            transform = np.eye(4)
            q = tr.rotation
            transform[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            p = tr.translation
            transform[:3, 3] = np.array([p.x, p.y, p.z]) * 1000
            body = transform @ body
        return body

    def fixture(self, name, profile, observation, table_z, mesh_root):
        settings = profile["fixture"]["collision"]
        pose = np.array(observation["T_base_fixture"])
        pose[2, 3] = table_z
        if settings["kind"] == "box":
            pose[2, 3] += settings["size_mm"][2] / 2
            return box(name, pose, settings["size_mm"], self.frame)
        path = (Path(mesh_root) / settings["file"]).resolve()
        if not path.is_relative_to(Path(mesh_root).resolve()):
            raise ValueError("mesh path escapes the asset directory")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != settings["sha256"]:
            raise ValueError("fixture mesh SHA256 mismatch")
        count = struct.unpack_from("<I", raw, 80)[0]
        if len(raw) != 84 + count * 50:
            raise ValueError("invalid binary STL size")
        mesh = Mesh()
        for index in range(count):
            coordinates = struct.unpack_from("<12f", raw, 84 + index * 50)[3:]
            vertices = np.array(coordinates).reshape(3, 3)
            if not np.isfinite(vertices).all():
                raise ValueError("nonfinite STL vertex")
            first = len(mesh.vertices)
            mesh.vertices.extend(Point(x=float(x), y=float(y), z=float(z)) for x, y, z in vertices)
            mesh.triangles.append(MeshTriangle(vertex_indices=[first, first + 1, first + 2]))
        item = CollisionObject()
        item.id = name
        item.header.frame_id = self.frame
        item.meshes = [mesh]
        item.mesh_poses = [ArmMotion.pose(pose)]
        item.operation = CollisionObject.ADD
        return item

    def attach(self, held_id, source_id, local_body, size, tool, touch_links):
        item = AttachedCollisionObject()
        item.link_name = tool
        item.touch_links = touch_links
        item.object = box(held_id, local_body, size, tool)
        self.update([remove(source_id, self.frame)], [item])

    def detach(self, held_id, world_id, body_pose, size):
        matches = [
            item
            for item in self.read().robot_state.attached_collision_objects
            if item.object.id == held_id
        ]
        if len(matches) != 1:
            raise ValueError("held workpiece model is missing or ambiguous")
        item = deepcopy(matches[0])
        item.object.operation = CollisionObject.REMOVE
        self.update(attached=[item])
        self.update([remove(held_id, self.frame), box(world_id, body_pose, size, self.frame)])

    def close(self, node):
        node.destroy_client(self.query)
        node.destroy_client(self.apply)
        node.destroy_client(self.model_client)
