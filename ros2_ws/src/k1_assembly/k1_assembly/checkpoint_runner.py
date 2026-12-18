"""Atomic, structured checkpoints; no business subprocesses or stdout protocol."""

from datetime import datetime, timezone
from copy import deepcopy
import json
from pathlib import Path
import uuid
import sys
import time

from .configuration import ConfigurationError, read_json


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    # Windows indexers can briefly hold an existing report without delete
    # sharing. Retry only this atomic filesystem operation, never a robot step.
    for attempt in range(6):
        try:
            temporary.replace(path)
            return
        except PermissionError as error:
            if (
                sys.platform != "win32"
                or getattr(error, "winerror", None) not in [5, 32, 33]
                or attempt == 5
            ):
                raise
            time.sleep(0.01 * 2**attempt)


def now():
    return datetime.now(timezone.utc).isoformat()


class CheckpointRunner:
    def __init__(
        self,
        directory,
        workpiece,
        command,
        execute,
        fingerprint,
        feedback=lambda stage, detail: None,
        cancelled=lambda: False,
        resume=None,
        report_directory=None,
        stage_interval_s=0.0,
    ):
        self.directory = Path(directory)
        self.path = self.directory / "result.json"
        self.feedback = feedback
        self.cancelled = cancelled
        self.report_directory = report_directory
        # 阶段之间的停顿：给气缸、螺丝机这类有机械惯性的执行器留出稳定时间，
        # 也让人能看清每步到底在做什么。预览不动机构，所以不暂停。
        self.stage_interval_s = float(stage_interval_s)
        self.report = dict(
            workpiece=workpiece,
            command=command,
            execute=execute,
            fingerprint=fingerprint,
            status="running",
            started_at=now(),
            active_stage=None,
            stages=[],
            state={},
            report_path=str(self.path),
        )
        if report_directory:
            self.report.update(report_directory.metadata())
        if resume:
            prior = read_json(resume)
            if any(
                prior.get(k) != self.report[k]
                for k in ["workpiece", "command", "fingerprint", "execute"]
            ):
                raise ConfigurationError(
                    "RESUME_MISMATCH",
                    "checkpoint configuration, workpiece, command or mode changed",
                )
            if prior.get("status") not in ["failed", "canceled"]:
                raise ConfigurationError("RESUME_MISMATCH", "only stopped cycles can resume")
            # A partially attempted physical stage has no verified endpoint.
            # Require operator recovery rather than silently repeating grasp/screw.
            if any(
                s["status"] != "verified" and s.get("motion_started", False)
                for s in prior["stages"]
            ):
                raise ConfigurationError(
                    "RECOVERY_REQUIRED",
                    "an attempted stage is unverified; restore a verified state before resuming",
                )
            self.report.update(
                stages=[s for s in prior["stages"] if s["status"] == "verified"],
                state=prior.get("verified_state", {}),
                resumed_from=str(resume),
            )
        self.flush()

    @property
    def state(self):
        return self.report["state"]

    def flush(self):
        if self.report_directory and self.report["status"] != "running":
            self.report_directory.finish(self.report, atomic_json)
            self.directory = self.report_directory.path
            self.path = self.directory / "result.json"
        atomic_json(self.path, self.report)

    def check_cancel(self):
        if self.cancelled():
            raise InterruptedError("action canceled")

    def dwell(self, seconds):
        """可取消的等待：分片 sleep，取消请求最迟 50ms 内生效。"""
        deadline = time.monotonic() + float(seconds)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.check_cancel()
            time.sleep(min(0.05, remaining))

    def motion_started(self):
        self.check_cancel()
        if not self.report["execute"]:
            raise RuntimeError("physical command attempted in preview/prepare mode")
        self.report["stages"][-1]["motion_started"] = True
        self.flush()

    def step(self, name, operation):
        self.check_cancel()
        if any(s["name"] == name and s["status"] == "verified" for s in self.report["stages"]):
            return
        if self.stage_interval_s > 0 and self.report["execute"] and self.report["stages"]:
            self.dwell(self.stage_interval_s)
        self.report["active_stage"] = name
        entry = dict(name=name, status="running", started_at=now())
        self.report["stages"].append(entry)
        self.flush()
        self.feedback(name, "running")
        try:
            details = operation() or {}
            self.check_cancel()
            entry.update(status="verified", finished_at=now(), details=details)
            self.report["verified_state"] = deepcopy(self.state)
            self.flush()
            self.feedback(name, "verified")
        except BaseException as exc:
            entry.update(
                status="canceled" if isinstance(exc, InterruptedError) else "failed",
                reason=str(exc),
                finished_at=now(),
            )
            self.fail(exc)
            raise

    def fail(self, error):
        if self.report["status"] in {"failed", "canceled"}:
            self.flush()
            return
        self.report.update(
            status="canceled" if isinstance(error, InterruptedError) else "failed",
            error_code=getattr(
                error, "code", "CANCELED" if isinstance(error, InterruptedError) else "STAGE_FAILED"
            ),
            reason=str(error) or type(error).__name__,
            finished_at=now(),
        )
        self.flush()

    def complete(self, status="completed_and_returned"):
        self.check_cancel()
        self.report.update(status=status, active_stage=None, finished_at=now())
        self.flush()
        return self.report
