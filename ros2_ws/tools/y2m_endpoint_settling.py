"""Confirm a measured trajectory endpoint without a fixed post-motion dwell."""

import math
import time


START_TOLERANCE_RAD = math.radians(.2)


def wait_for_settled_endpoint(
        spin_once, sample, expected, *, check_health=lambda: None,
        clock=time.monotonic, timeout=3., stable_s=.1,
        max_change_rad=math.radians(.02), max_age_s=.5):
    if not expected or not all(math.isfinite(v) for v in expected.values()):
        raise ValueError("Expected endpoint joints must be finite and nonempty")
    if any(not math.isfinite(v) or v < 0
           for v in (timeout, stable_s, max_change_rad, max_age_s)):
        raise ValueError("Settling settings must be finite and nonnegative")
    started = clock()
    frames = []
    newest_stamp = -1
    newest_receipt = float("-inf")
    error = None
    while True:
        check_health()
        now = clock()
        current = sample()
        if current is not None:
            stamp = current["stamp_ns"]
            receipt = current["received_monotonic_s"]
            age = now-receipt
            if not math.isfinite(age) or not 0 <= age <= max_age_s:
                frames = []
            elif stamp > newest_stamp and receipt > newest_receipt:
                newest_stamp, newest_receipt = stamp, receipt
                positions = current["positions"]
                if not all(n in positions and math.isfinite(positions[n]) for n in expected):
                    frames = []
                else:
                    error = max(abs(positions[n]-q) for n, q in expected.items())
                    if error > START_TOLERANCE_RAD:
                        frames = []
                    else:
                        candidate = frames + [(receipt, dict(positions))]
                        spread = max(max(f[1][n] for f in candidate)
                                     - min(f[1][n] for f in candidate) for n in expected)
                        frames = [candidate[-1]] if spread > max_change_rad else candidate
                        if len(frames) >= 3 and receipt-frames[0][0] >= stable_s:
                            return dict(
                                elapsed_s=now-started, settled_stamp_ns=stamp,
                                positions=dict(positions), endpoint_joint_error_rad=error,
                                distinct_frame_count=len(frames))
        remaining = timeout-(now-started)
        if remaining <= 0:
            raise RuntimeError(f"Endpoint not settled after {timeout}s; max endpoint error={error}")
        spin_once(min(.02, remaining))
