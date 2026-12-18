"""Single public CLI for full cycles, individual phases and explicit recovery."""

import argparse
import json
import sys


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--command",
        default="full_cycle",
        choices=[
            "full_cycle",
            "pick_place",
            "regrasp",
            "prepare_scene",
            "fasten_cycle",
            "unload",
            "move_pose",
        ],
    )
    parser.add_argument("--workpiece", default="A", type=str.upper)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--fixture-empty-confirmed", action="store_true")
    parser.add_argument(
        "--fixture-loaded-confirmed", action="store_true",
        help="unload only: confirm a manually seated part at the configured fixture pose",
    )
    parser.add_argument("--output-clear-confirmed", action="store_true")
    parser.add_argument("--staging-clear-confirmed", action="store_true",
                        help="regrasp only: confirm fixture center + world Y 300mm is clear")
    parser.add_argument("--resume-report", help="single-phase report path relative to data_root")
    parser.add_argument("--pose-mm", help="right-arm 4x4 transform encoded as JSON")
    args = parser.parse_args(argv)
    if args.command == "prepare_scene" and args.execute:
        parser.error("prepare_scene must omit --execute")
    if args.fixture_loaded_confirmed and args.command != "unload":
        parser.error("--fixture-loaded-confirmed is only valid with --command unload")
    if args.fixture_loaded_confirmed and args.fixture_empty_confirmed:
        parser.error("fixture cannot be confirmed both loaded and empty")
    payload = dict(
        workpiece=args.workpiece,
        fixture_empty_confirmed=args.fixture_empty_confirmed,
        fixture_loaded_confirmed=args.fixture_loaded_confirmed,
        output_clear_confirmed=args.output_clear_confirmed,
        staging_clear_confirmed=args.staging_clear_confirmed,
    )
    if args.resume_report:
        payload["resume_report"] = args.resume_report
    if args.pose_mm:
        payload["pose_mm"] = json.loads(args.pose_mm)
    return args, payload


def main():
    import rclpy
    from rclpy.action import ActionClient
    from k1_assembly_interfaces.action import Execute

    args, payload = parse_arguments()
    rclpy.init()
    node = rclpy.create_node("assembly_client")
    client = ActionClient(node, Execute, "/assembly/run")
    handle = None
    exit_code = 1
    try:
        if not client.wait_for_server(timeout_sec=5):
            raise RuntimeError("/assembly/run unavailable; start assembly_bringup.launch.py")

        def feedback(message):
            print("阶段:", message.feedback.stage, message.feedback.detail, flush=True)

        pending = client.send_goal_async(
            Execute.Goal(
                command=args.command, execute=args.execute, arguments_json=json.dumps(payload)
            ),
            feedback_callback=feedback,
        )
        rclpy.spin_until_future_complete(node, pending)
        handle = pending.result()
        if not handle or not handle.accepted:
            raise RuntimeError("task rejected: coordinator busy, faulted, or unavailable")
        future = handle.get_result_async()
        rclpy.spin_until_future_complete(node, future)
        wrapped = future.result()
        result = wrapped.result
        if result.success and wrapped.status == 4:
            print("执行成功" if args.execute else "预览完成（未执行运动）")
            report = json.loads(result.report_json)
            print("报告:", report.get("report_path", ""))
            exit_code = 0
        else:
            details = json.loads(result.report_json or "{}")
            print("执行失败 [" + (result.error_code or "UNKNOWN") + "]", file=sys.stderr)
            print("失败阶段:", details.get("stage", "preflight"), file=sys.stderr)
            print("具体原因:", details.get("reason") or result.message, file=sys.stderr)
            print("报告:", details.get("report_path", ""), file=sys.stderr)
    except KeyboardInterrupt:
        if handle and handle.accepted:
            cancel = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node, cancel, timeout_sec=5)
            future = handle.get_result_async()
            rclpy.spin_until_future_complete(node, future, timeout_sec=30)
            print(
                "取消已确认" if future.done() else "取消尚未确认；检查服务端和控制器状态",
                file=sys.stderr,
            )
    except Exception as error:
        print("执行失败:", error, file=sys.stderr)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    raise SystemExit(exit_code)
