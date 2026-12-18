"""Offline comparison of pinned Y2-M loading logs; never controls hardware."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


BASELINE_STAGES = ("locate", "hover", "descend_120mm", "close",
                   "fixture_above", "fixture_seat", "release")
OPTIMIZED_STAGES = ("locate", "plan_cycle", "pick", "close", "place", "release")
PARALLEL_STAGES = ("locate", "plan_pick", "pick", "close", "wait_place", "place", "release")


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_run(path):
    path = path.resolve()
    workflow = read(path / "workflow.json")
    events = workflow.get("events", [])
    stages = {event["stage"]: float(event["elapsed_s"]) for event in events}
    if len(stages) != len(events) or any(not math.isfinite(t) or t < 0 for t in stages.values()):
        raise ValueError(f"Invalid stage durations: {path}")
    complete = workflow["status"] == "complete"
    order = tuple(event["stage"] for event in events)
    has_return = order[-1:] == ("initialize",)
    loading_order = order[:-1] if has_return else order
    if complete and loading_order not in (BASELINE_STAGES, OPTIMIZED_STAGES, PARALLEL_STAGES):
        raise ValueError(f"Not a complete recognized loading cycle: {path}")
    if complete and workflow.get("scope") == "automatic_loading_and_initialize" and not has_return:
        raise ValueError(f"Missing final initialization stage: {path}")
    expected_motion = (("hover", "descend_120mm", "fixture_above", "fixture_seat")
                       if loading_order == BASELINE_STAGES else ("pick", "place"))
    if has_return:
        expected_motion += ("initialize",)
    executions = []
    sources = [path / "workflow.json", path / "config.json", path / "locate/target.json"]
    for stage in expected_motion:
        file = path / f"{stage}_execution/execution.json"
        if not file.exists():
            if complete:
                raise ValueError(f"Missing motion evidence: {file}")
            continue
        data = read(file)
        sources.append(file)
        if complete and (data.get("outcome") != "action_succeeded_endpoint_matched"
                         or data.get("action_status") != 4
                         or data.get("moveit_error_code") != 1):
            raise ValueError(f"Motion did not succeed: {file}")
        send_time = data.get("goal_send_monotonic_s")
        feedback = [float(event["monotonic_s"]) for event in data.get("events", [])
                    if event.get("state") == "Solution was found and executed."]
        window = max(feedback)-send_time if feedback and send_time is not None else None
        executions.append(dict(stage=stage, planned_duration_s=data.get("duration_s"),
                               action_feedback_window_s=window))
    release = path / "release/release.json"
    if complete:
        if not release.exists() or read(release).get("release_confirmed") is not True:
            raise ValueError(f"Release not confirmed: {path}")
        sources.append(release)
    target = read(path / "locate/target.json")
    sources.extend(file for file in path.glob("*_plan/*.json")
                   if file.name in ("trajectory.json", "start_state.json", "report.json"))
    sources.extend(path.glob("*_execution/slowed_trajectory.json"))
    background_file = path / "background_place.json"
    background = read(background_file) if background_file.exists() else None
    return_file = path / "background_return.json"
    return_background = read(return_file) if return_file.exists() else None
    if return_background:
        sources.append(return_file)
    overlap = None
    if background:
        sources.append(background_file)
        begin, end = (background.get(key) for key in
                      ("started_monotonic_s", "finished_monotonic_s"))
        windows = [event for event in events if event["stage"] in ("pick", "close")]
        if begin is not None and end is not None and all(
                "started_monotonic_s" in event and "finished_monotonic_s" in event
                for event in windows):
            overlap = sum(max(0., min(end, event["finished_monotonic_s"]) -
                              max(begin, event["started_monotonic_s"])) for event in windows)
    return dict(
        run=str(path), status=workflow["status"], software_completed=complete,
        mode=workflow.get("mode", "serial"),
        physical_success="not_independently_verified_by_this_report",
        stages_s=stages,
        stage_accounted_total_s=sum(stages[key] for key in loading_order) if complete else None,
        post_release_initialize_s=stages.get("initialize"),
        full_stage_accounted_total_s=sum(stages.values()) if complete else None,
        wall_cycle_s=workflow.get("elapsed_s"),
        loading_wall_s=workflow.get("loading_elapsed_s"),
        completed_stages_subtotal_s=sum(stages.values()),
        # Stage wall time is measured; a motion plan duration is not physical timing.
        executions=executions,
        planned_motion_sum_s=sum(item["planned_duration_s"] for item in executions
                                 if item["planned_duration_s"] is not None
                                 and item["stage"] != "initialize"),
        observed_action_windows_sum_s=(
            sum(item["action_feedback_window_s"] for item in executions
                if item["stage"] != "initialize")
            if executions and all(item["action_feedback_window_s"] is not None
                                  for item in executions if item["stage"] != "initialize") else None),
        config=read(path / "config.json"),
        vision_point_m=target["vision_point_m"],
        yaw_base_deg=target["yaw_base_deg"],
        failure_stage=workflow.get("stage") if not complete else None,
        failure_reason=workflow.get("error"),
        background_plan=background,
        background_return_plan=return_background,
        planning_pick_close_overlap_s=overlap,
        source_sha256={str(file.relative_to(path)): sha256(file)
                       for file in sources if file.exists()},
    )


def compare_runs(baseline_path, candidate_paths):
    baseline = summarize_run(baseline_path)
    if not baseline["software_completed"]:
        raise ValueError("Pinned baseline must be a completed loading cycle")
    candidates = [summarize_run(path) for path in candidate_paths]
    if len({row["run"] for row in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate run")
    successes = [row for row in candidates if row["software_completed"]]
    reference = baseline["stage_accounted_total_s"]
    for row in candidates:
        row["config_matches_baseline"] = row["config"] == baseline["config"]
        row["vision_position_delta_m"] = math.dist(row["vision_point_m"],
                                                  baseline["vision_point_m"])
        row["vision_yaw_delta_deg"] = (
            row["yaw_base_deg"]-baseline["yaw_base_deg"]+180.) % 360.-180.
        row["saved_s"] = (reference-row["stage_accounted_total_s"]
                          if row["software_completed"] else None)
        row["reduction_percent"] = (100.*row["saved_s"]/reference
                                    if row["software_completed"] else None)
    values = [row["stage_accounted_total_s"] for row in successes]
    summary = dict(attempts=len(candidates), software_completed=len(successes),
                   stopped=len(candidates)-len(successes),
                   baseline_s=reference, mean_s=mean(values) if values else None,
                   median_s=median(values) if values else None)
    if values:
        summary.update(mean_saved_s=reference-mean(values),
                       mean_reduction_percent=100.*(reference-mean(values))/reference)
    return dict(
        scope="right_arm_loading_through_release_only",
        timing_definition="sum_of_measured_stage_elapsed_s_through_release; return and entry/exit gaps excluded",
        baseline=baseline, candidates=candidates, summary=summary,
        caveats=[
            "Small, unpaired sample; not a repeatability or acceptance claim.",
            "Part locations/headings and actual paths differ; not an identical-path speed test.",
            "Failures are counted, never averaged as short successful cycles.",
            "Failed-run stage subtotal omits the unrecorded failed-stage duration.",
            "Software completion is not independent physical seating verification.",
            "Planned duration and action-feedback window are not measured pure motor motion.",
        ],
    )


def markdown(report):
    summary = report["summary"]
    lines = [
        "# Y2-M 上件用时初步对照", "",
        "口径：从识别至松爪各阶段实测耗时之和；不含初始化、未记录的进出程序开销，"
        "也不含左臂锁付、退臂和下件。", "",
        "| 版本/运行 | 程序结果 | 计入阶段总耗时 | 相比基线 |",
        "| --- | --- | --- | --- |",
        f"| 基线 {Path(report['baseline']['run']).name} | 完成 | "
        f"{summary['baseline_s']:.3f} s | 固定参考 |",
    ]
    for row in report["candidates"]:
        if row["software_completed"]:
            lines.append(f"| {Path(row['run']).name} | 完成 | "
                         f"{row['stage_accounted_total_s']:.3f} s | "
                         f"减少 {row['saved_s']:.3f} s / {row['reduction_percent']:.2f}% |")
        else:
            lines.append(f"| {Path(row['run']).name} | 停止于 {row['failure_stage']} | "
                         "不计成功均值 | 失败保留 |")
    if summary["mean_s"] is not None:
        lines += ["", f"新版完成记录均值 **{summary['mean_s']:.3f} s**，"
                  f"比这轮基线减少 **{summary['mean_saved_s']:.3f} s"
                  f"（{summary['mean_reduction_percent']:.2f}%）**。"]
    lines += ["", "## 阶段拆分", "",
              "| 运行 | 识别 | 提前规划 | 运动阶段合计（含该阶段开销） | 夹爪阶段合计 | 松爪后返回（另列） |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in [report["baseline"], *report["candidates"]]:
        if not row["software_completed"]:
            continue
        stages = row["stages_s"]
        motion = sum(stages.get(stage, 0.) for stage in
                     ("hover", "descend_120mm", "fixture_above", "fixture_seat", "pick", "place"))
        foreground_plan = sum(stages.get(key, 0.) for key in
                              ("plan_cycle", "plan_pick", "wait_place"))
        lines.append(f"| {Path(row['run']).name} | {stages.get('locate', 0.):.3f} s | "
                     f"{foreground_plan:.3f} s | {motion:.3f} s | "
                     f"{stages.get('close', 0.)+stages.get('release', 0.):.3f} s | "
                     f"{stages.get('initialize', 0.):.3f} s |")
    lines += ["", "## 证据边界", "",
              f"- 基线1轮，新版{summary['attempts']}次尝试，其中"
              f"{summary['software_completed']}次程序完成、{summary['stopped']}次停止。",
              "- 结果为小样本现场初步对照，不是统计验收；程序完成不等于独立验证工件落座。",
              "- 工件位置/朝向不同，不把这组数据解释成严格相同轨迹的加速比。",
              "- 旧版运动阶段同时含规划等开销；新版提前规划单列，不能直接拿运动阶段一栏作整轮分母。",
              "- 并行版提前规划栏为plan_pick与wait_place；后台规划单独记录，不重复加到总耗时。",
              "- 松爪后返回初始化位耗时另列，不加入上件至松爪的旧基线口径；整轮墙钟时间包含返回。",
              "- 原始轨迹、起点、反馈、配置均留在原输出目录；report.json记录引用文件SHA-256。",
              "- 保存的是实验数据与轨迹，不是旧版完整可执行源码快照。",
              "- 失败的已完成阶段小计不含失败阶段耗时，不能拿来比较完整周期。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare_runs(args.baseline, args.run)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    (args.output / "REPORT.md").write_text(markdown(report))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
