"""Shared diagnostics timing for the observed 2 Hz gripper publisher."""

import math
import time


JAW_FEEDBACK_TIMEOUT_S = 1.5
JAW_OPENING_TOLERANCE = 2


def opening_matches(values, target):
    try:
        opening = int(values["openlen"])
    except (KeyError, ValueError, TypeError):
        return False
    return 0 <= opening <= 1000 and abs(opening-target) <= JAW_OPENING_TOLERANCE


def jaw_is_open(values):
    """Accept observed full opening despite the driver's latched status 4."""
    status = values.get("status")
    target = values.get("follow_target", "1000")
    # The driver's -1 means no command observed since startup, not a close target.
    target_matches = (target == "1000" or
                      (target == "-1" and
                       (status == "1" or (status == "4" and values.get("follow") == "ok"))))
    return (values.get("error_code") == "0"
            and opening_matches(values, 1000)
            and status in ("1", "4")
            and values.get("follow") != "stalled"
            and target_matches)


def confirm_uncommanded_open(spin, latest, *, timeout_s=5., clock=time.monotonic):
    """Confirm startup full-open/status4 without inventing a driver command."""
    started = clock()
    stamps = set()
    while True:
        sample = latest()
        values = sample.get("values", {})
        now = clock()
        problem = feedback_problem(values, sample.get("received_monotonic_s"),
                                   now, sample.get("level", 0))
        if problem:
            raise RuntimeError(problem)
        if values.get("follow_target") != "-1" or values.get("status") != "4":
            if not jaw_is_open(values):
                raise RuntimeError(f"Right jaw changed during startup confirmation: {values}")
            return
        if not jaw_is_open(values):
            raise RuntimeError(f"Right jaw is not fully open during startup: {values}")
        stamps.add(sample["stamp_ns"])
        if len(stamps) >= 3 and now-started >= .5:
            return
        if now-started >= timeout_s:
            raise RuntimeError("Uncommanded full-open state was not confirmed by three fresh samples")
        spin(min(.05, timeout_s-(now-started)))


def wait_for_feedback(spin, ready, timeout_s=5., clock=time.monotonic):
    """Wait for usable feedback, not a mandatory full-duration sleep."""
    deadline = clock() + timeout_s
    while not ready():
        remaining = deadline-clock()
        if remaining <= 0:
            return False
        spin(min(.05, remaining))
    return True


def diagnostic_level(value):
    if isinstance(value, bytes):
        return int.from_bytes(value, "little")
    return int(value)


def feedback_problem(values, receipt, now, level=0):
    if receipt is None:
        return "No right-jaw diagnostic received"
    age = now - receipt
    if not math.isfinite(age) or age < 0 or age > JAW_FEEDBACK_TIMEOUT_S:
        return f"Right-jaw diagnostic stale: age={age:.3f}s"
    if diagnostic_level(level) >= 2:
        return f"Right-jaw driver diagnostic unhealthy: level={diagnostic_level(level)}"
    if values.get("error_code") != "0":
        return f"Right-jaw fault: error_code={values.get('error_code')}"
    return None
