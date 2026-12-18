"""Readable experiment folders, finalized only after all task artifacts are closed."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import time


LOCAL_TIMEZONE = timezone(timedelta(hours=8), "Asia/Shanghai")


def outcome_name(status):
    if status == "running":
        return "running"
    if status == "dry_run_no_motion":
        return "preview"
    if status == "scene_prepared_no_motion":
        return "prepared"
    if status in {"completed_and_returned", "executed_and_verified", "success"}:
        return "success"
    if status in {"canceled", "cancelled"}:
        return "canceled"
    return "failed"


def rebase_paths(value, old, new):
    """Rewrite only absolute paths inside this folder; preserve unrelated report links."""
    if isinstance(value, dict):
        return {key: rebase_paths(item, old, new) for key, item in value.items()}
    if isinstance(value, list):
        return [rebase_paths(item, old, new) for item in value]
    if isinstance(value, str) and (
        value == old or value.startswith(old + "/") or value.startswith(old + "\\")
    ):
        return new + value[len(old):]
    return value


class ReportDirectory:
    def __init__(self, parent, command, workpiece, role):
        self.started = datetime.now(timezone.utc)
        self.monotonic_start = time.monotonic()
        self.finalized = False
        self.role = role
        local = self.started.astimezone(LOCAL_TIMEZONE)
        tokens = [command, workpiece] + ([role] if role != "planner" else [])
        tokens = [re.sub(r"[^A-Za-z0-9_-]", "-", str(t))[:48] or "unknown" for t in tokens]
        base = local.strftime("%Y-%m-%d_%H%M") + "_" + "_".join(tokens)
        parent = Path(parent)
        parent.mkdir(parents=True, exist_ok=True)
        index = 1
        while True:
            self.base = base + (f"_{index:02d}" if index > 1 else "")
            self.path = parent / (self.base + "_running")
            if any(parent.glob(self.base + "_*")):
                index += 1
                continue
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                index += 1

    def metadata(self):
        return dict(
            started_at=self.started.isoformat(),
            experiment_time=self.started.astimezone(LOCAL_TIMEZONE).isoformat(),
            timezone="Asia/Shanghai",
            report_role=self.role,
            report_id=self.base,
            report_path=str(self.path / "result.json"),
        )

    def finish(self, report, write_json):
        if self.finalized and self.final_status == report["status"]:
            report["report_path"] = str(self.path / "result.json")
            return
        report.setdefault("finished_at", datetime.now(timezone.utc).isoformat())
        report["duration_s"] = round(max(0.0, time.monotonic() - self.monotonic_start), 6)
        report["outcome"] = outcome_name(report["status"])
        old = self.path
        report["report_path"] = str(old / "result.json")
        # Always leave a complete result even if a file viewer blocks the directory rename.
        write_json(old / "result.json", report)
        stem = f"{self.base}_{report['duration_s']:.0f}s"
        target = old.with_name(stem)
        index = 2
        while target != old and target.exists():
            target = old.with_name(stem + f"_{index:02d}")
            index += 1
        for attempt in range(6):
            if target == old:
                break
            try:
                old.rename(target)
                self.path = target
                break
            except OSError as error:
                if attempt == 5:
                    report["directory_rename_warning"] = str(error)
                else:
                    time.sleep(0.01 * 2**attempt)
        if self.path != old:
            updated = rebase_paths(report, str(old), str(self.path))
            report.clear()
            report.update(updated)
            for artifact in self.path.rglob("*.json"):
                if artifact == self.path / "result.json":
                    continue
                original = json.loads(artifact.read_text(encoding="utf-8"))
                updated = rebase_paths(original, str(old), str(self.path))
                if updated != original:
                    write_json(artifact, updated)
        self.finalized = True
        self.final_status = report["status"]
        report["report_path"] = str(self.path / "result.json")
        write_json(self.path / "result.json", report)
