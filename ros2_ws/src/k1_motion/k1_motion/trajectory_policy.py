"""Pure payload clearance and Cartesian timing guards; millimetres."""

import itertools
import math
import numpy as np


def cartesian_speedup_factor(base_factor, speedup, geometry, direction="down"):
    if direction not in ("down", "up"):
        raise ValueError("Cartesian boost direction must be down/up")
    if (
        isinstance(speedup, bool)
        or not isinstance(speedup, (int, float))
        or not math.isfinite(speedup)
        or not 1 <= speedup <= 3
    ):
        raise ValueError("additional Cartesian speedup must be within 1..3")
    if speedup > 1:
        if geometry is None:
            raise ValueError("extra speedup requires a verified Cartesian path")
        start, end, _ = geometry
        dz = end[2, 3] - start[2, 3]
        if (direction == "down" and dz >= -0.1) or (direction == "up" and dz <= 0.1):
            raise ValueError("extra speedup does not match Cartesian direction")
        if base_factor / speedup < 1:
            raise ValueError("Cartesian boost exceeds nominal retimed trajectory speed")
    return base_factor / speedup


def payload_corners(local_body, dimensions):
    T = np.asarray(local_body, float)
    dims = np.asarray(dimensions, float)
    if (
        T.shape != (4, 4)
        or dims.shape != (3,)
        or not np.isfinite(T).all()
        or not np.isfinite(dims).all()
        or (dims <= 0).any()
    ):
        raise ValueError("invalid payload geometry")
    corners = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3))) * dims / 2
    return corners @ T[:3, :3].T + T[:3, 3]


def payload_guard(start_tip, local_body, dimensions, table_z):
    """Reject table penetration or >2mm lateral travel before 2mm clearance."""
    corners = payload_corners(local_body, dimensions)
    origin = np.asarray(start_tip, float).copy()

    def check(tip):
        tip = np.asarray(tip, float)
        if tip.shape != (4, 4) or not np.isfinite(tip).all():
            raise ValueError("invalid live payload pose")
        bottom = float((corners @ tip[:3, :3].T + tip[:3, 3])[:, 2].min())
        lateral = float(np.linalg.norm(tip[:2, 3] - origin[:2, 3]))
        if bottom < table_z - 0.2:
            raise ValueError(f"payload below table plane: {bottom:.3f}mm")
        if lateral > 2 and bottom < table_z + 2:
            raise ValueError(
                "payload lateral motion before table clearance; direct transfer rejected"
            )
        return dict(payload_bottom_z_mm=bottom, lateral_from_grasp_mm=lateral)

    return check
