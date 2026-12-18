"""Draw an operator-selected boundary in RViz; never send a planning request."""

import json
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point, PointStamped
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from plan_y2m_right_boundary import Y_MIN, Z_MIN


FRAME = "base_link"
TOPIC = "/tianlian_preview/right_boundary"
REFERENCE = (
    Path(__file__).resolve().parents[2]
    / "docs/y2m_right_table_right_near_reference_20261208.json"
)


def make_markers(x, y, z):
    markers = MarkerArray()
    blue = (0.10, 0.70, 1.00)
    amber = (1.00, 0.61, 0.14)
    white = (1.0, 1.0, 1.0)

    def add(kind, center, scale, rgb, opacity=1.0, text=""):
        m = Marker()
        m.header.frame_id = FRAME
        m.ns, m.id = "right_boundary_preview", len(markers.markers)
        m.type = kind
        m.pose.position.x, m.pose.position.y, m.pose.position.z = center
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = scale
        m.color.r, m.color.g, m.color.b = rgb
        m.color.a = opacity
        m.text = text
        m.lifetime.sec = 3
        markers.markers.append(m)
        return m

    # Patch sizes are for visualization only; the center planes define the limits.
    add(Marker.CUBE, (x, y + 0.05, z), (0.52, 0.46, 0.002), blue, 0.32)
    add(Marker.CUBE, (x, y, z + 0.08), (0.52, 0.002, 0.38), amber, 0.32)
    add(Marker.SPHERE, (x, y, z), (0.037, 0.037, 0.037), white)
    for delta, color in [((0, 0, 0.17), blue), ((0, 0.16, 0), amber)]:
        m = add(Marker.ARROW, (0.0, 0.0, 0.0), (0.012, 0.027, 0.035), color)
        m.points = [Point(x=x, y=y, z=z),
                    Point(x=x + delta[0], y=y + delta[1], z=z + delta[2])]
    add(Marker.TEXT_VIEW_FACING, (x + 0.26, y + 0.15, z - 0.04),
        (0.0, 0.0, 0.038), blue, text=f"MIN Z: {z * 1000:.0f} mm")
    add(Marker.TEXT_VIEW_FACING, (x + 0.16, y, z + 0.29),
        (0.0, 0.0, 0.038), amber, text=f"RIGHT Y: {y * 1000:.0f} mm")
    add(Marker.TEXT_VIEW_FACING, (x, y + 0.20, z + 0.18),
        (0.0, 0.0, 0.033), white, text="ABOVE + INWARD")
    return markers


def main():
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))["driver_end_pose"]
    point = PointStamped()
    point.header.frame_id = ref["frame_id"]
    point.point.x, point.point.y, point.point.z = ref["position_m"]
    rclpy.init()
    node = rclpy.create_node("y2m_right_boundary_preview", enable_rosout=False,
                             start_parameter_services=False)
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    try:
        deadline = time.monotonic() + 8
        while True:
            rclpy.spin_once(node, timeout_sec=0.15)
            try:
                tf = buffer.lookup_transform(FRAME, point.header.frame_id, Time())
                break
            except TransformException:
                if time.monotonic() >= deadline:
                    raise
        stamp = tf.header.stamp.sec + tf.header.stamp.nanosec / 1e9
        if abs(time.time() - stamp) > 2:
            raise RuntimeError("Expected fresh TF from the current robot stance")
        p = do_transform_point(point, tf).point
        if not all(math.isfinite(v) for v in (p.x, p.y, p.z)):
            raise RuntimeError("Non-finite reference position")
        print(f"Reference {FRAME} (m): x={p.x:.6f} y={p.y:.6f} z={p.z:.6f}; "
              f"preview region: y >= {Y_MIN:.6f}, z >= {Z_MIN:.6f}", flush=True)
        markers = make_markers(p.x, Y_MIN, Z_MIN)
        pub = node.create_publisher(
            MarkerArray, TOPIC, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        )
        pub.publish(markers)
        timer = node.create_timer(0.5, lambda: pub.publish(markers))
        rclpy.spin(node)
        node.destroy_timer(timer)
    except KeyboardInterrupt:
        pass
    finally:
        listener.unregister()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
