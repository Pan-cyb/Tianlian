"""An isolated, planning-only child; never send control commands from this job."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class BackgroundPlacePlan:
    def __init__(self, output):
        self.output = Path(output)
        self.log = (self.output / "background_place.log").open("x")
        try:
            self.process = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).with_name("prepare_y2m_place.py")),
                 "--run", str(self.output.resolve())],
                stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception:
            self.log.close()
            raise

    def _report(self, stage):
        name = "background_place.json" if stage == "place" else "background_return.json"
        path = self.output / name
        return json.loads(path.read_text()) if path.exists() else None

    def raise_if_failed(self, stage="place"):
        report = self._report(stage)
        if report and report.get("status") == "complete":
            return
        if report and report.get("status") == "failed":
            raise RuntimeError(f"Background {stage} planning failed: {report.get('error')}; "
                               f"see {self.output / 'background_place.log'}")
        code = self.process.poll()
        if code is not None and code != 0:
            raise RuntimeError(f"Background {stage} planning failed ({code}); "
                               f"see {self.output / 'background_place.log'}")

    def wait(self, timeout=120., *, stage="place"):
        deadline = time.monotonic()+timeout
        while True:
            self.raise_if_failed(stage)
            report = self._report(stage)
            if report and report.get("status") == "complete":
                return report
            if self.process.poll() is not None:
                raise RuntimeError(f"Background {stage} planning did not produce a ready report")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Background {stage} planning timeout; no {stage} execution")
            time.sleep(.01)

    def close(self):
        try:
            if self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=5.)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    self.process.wait()
        finally:
            self.log.close()


def main():
    import argparse
    from run_y2m_loading import LoadingRun, read, save
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    report = dict(status="planning", planning_only=True, execution_requested=False,
                  started_monotonic_s=time.monotonic())
    save(args.run / "background_place.json", report)
    runner = LoadingRun(args.run, read(args.run / "config.json"))
    try:
        runner.prepare_place()
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=str(error) or "Interrupted")
    finally:
        report["finished_monotonic_s"] = time.monotonic()
        save(args.run / "background_place.json", report)
    if report["status"] != "complete":
        runner.close_ros()
        raise SystemExit(1)
    # Publish place readiness before starting the independent return calculation.
    report = dict(status="planning", planning_only=True, execution_requested=False,
                  started_monotonic_s=time.monotonic())
    save(args.run / "background_return.json", report)
    try:
        runner.prepare_return()
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        report.update(status="failed", error=str(error) or "Interrupted")
    finally:
        runner.close_ros()
        report["finished_monotonic_s"] = time.monotonic()
        save(args.run / "background_return.json", report)
    if report["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
