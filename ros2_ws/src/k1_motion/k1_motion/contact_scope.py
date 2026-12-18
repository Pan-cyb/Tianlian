"""Restore the original collision matrix even after cancellation or failure."""

import copy
from contextlib import contextmanager
from .cancellation import uncancelled
from moveit_msgs.msg import PlanningScene, AllowedCollisionEntry
from moveit_msgs.srv import GetPlanningScene, ApplyPlanningScene
from moveit_msgs.msg import PlanningSceneComponents


class CollisionPolicyStateUnknown(RuntimeError):
    code = "CONTROL_STATE_UNKNOWN"


def matrix_with_pairs(original, pairs, enabled=True):
    matrix = copy.deepcopy(original)
    for name in dict.fromkeys(n for pair in pairs for n in pair):
        if name not in matrix.entry_names:
            defaults = dict(zip(matrix.default_entry_names, matrix.default_entry_values))
            values = []
            for existing, row in zip(matrix.entry_names, matrix.entry_values):
                value = defaults.get(existing, defaults.get(name, False))
                row.enabled.append(value)
                values.append(value)
            matrix.entry_names.append(name)
            matrix.entry_values.append(AllowedCollisionEntry(enabled=values + [False]))
    for left, right in pairs:
        a = matrix.entry_names.index(left)
        b = matrix.entry_names.index(right)
        matrix.entry_values[a].enabled[b] = enabled
        matrix.entry_values[b].enabled[a] = enabled
    return matrix


@contextmanager
def allowed_pairs(motion, node, pairs, enabled=True):
    query = node.create_client(GetPlanningScene, "/get_planning_scene")
    apply = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
    try:
        if not query.wait_for_service(timeout_sec=3) or not apply.wait_for_service(timeout_sec=3):
            raise ValueError("contact planning scene unavailable")
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        original = motion.wait(query.call_async(req), 5).scene.allowed_collision_matrix

        def update(matrix):
            request = ApplyPlanningScene.Request()
            request.scene = PlanningScene()
            request.scene.is_diff = True
            request.scene.allowed_collision_matrix = matrix
            if not motion.wait(apply.call_async(request), 5).success:
                raise ValueError("scoped contact update rejected")

        try:
            update(matrix_with_pairs(original, pairs, enabled))
            yield
        finally:
            try:
                with uncancelled():
                    update(original)
            except BaseException as error:
                raise CollisionPolicyStateUnknown(
                    f"collision matrix restoration not confirmed: {error}"
                ) from error
    finally:
        node.destroy_client(query)
        node.destroy_client(apply)
