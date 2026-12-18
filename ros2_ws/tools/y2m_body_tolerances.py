"""Shared body tolerances for the calibrated, fixed-head loading workflow."""

import math


# Head feedback is quantized; allow float32 conversion at the existing 0.6 deg edge.
HEAD_TOLERANCE_RAD = math.radians(.6) + 1e-6
HEAD_TOLERANCE_DEG = math.degrees(HEAD_TOLERANCE_RAD)


def nonmoving_joint_tolerance(name):
    if name == "torso_lift_joint":
        return .001
    if name in ("head_joint1", "head_joint2"):
        return HEAD_TOLERANCE_RAD
    return .01
