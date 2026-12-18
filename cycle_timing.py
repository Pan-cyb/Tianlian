"""Summarize completed cycle spans from CSV; no hardware or ROS interaction."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

COLUMNS = ("variant", "action", "cycle_id", "stage", "start_s", "end_s", "outcome")


def metrics(values):
    return {"n": len(values), "median_s": median(values),
            "p95_s_nearest_rank": sorted(values)[math.ceil(0.95 * len(values)) - 1]}


def summarize(path):
    cycles = defaultdict(list)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"expected CSV columns: {','.join(COLUMNS)}")
        for row in reader:
            variant, action, cycle_id, stage, start, end, outcome = (row[k] for k in COLUMNS)
            lo, hi = float(start), float(end)
            if not (variant and action and cycle_id and stage and math.isfinite(lo)
                    and math.isfinite(hi) and 0 <= lo < hi):
                raise ValueError(f"invalid span at CSV row {reader.line_num}")
            if (stage == "cycle" and outcome not in ("ok", "failed", "aborted")) or (
                    stage != "cycle" and outcome):
                raise ValueError(f"only the cycle row carries an outcome: CSV row {reader.line_num}")
            cycles[variant, action, cycle_id].append((stage, lo, hi, outcome))
    if not cycles:
        raise ValueError("no recorded cycles")

    groups = {}
    for (variant, action, cycle_id), spans in cycles.items():
        totals = [(lo, hi, outcome) for stage, lo, hi, outcome in spans if stage == "cycle"]
        if len(totals) != 1:
            raise ValueError(f"{variant}/{action}/{cycle_id}: expected exactly one cycle span")
        begin, finish, result = totals[0]
        last_end = {}
        sums = defaultdict(float)
        for stage, lo, hi, _ in sorted(spans, key=lambda x: x[1]):
            if not begin <= lo < hi <= finish:
                raise ValueError(f"{variant}/{action}/{cycle_id}: span {stage} outside cycle")
            if stage != "cycle":
                if lo < last_end.get(stage, begin):
                    raise ValueError(f"{variant}/{action}/{cycle_id}: overlapping spans for {stage}")
                last_end[stage] = hi
                sums[stage] += hi - lo
        group = groups.setdefault((variant, action), {
            "outcomes": {"ok": 0, "failed": 0, "aborted": 0},
            "cycles_s": [], "stages_s": defaultdict(list),
        })
        group["outcomes"][result] += 1
        if result == "ok":
            group["cycles_s"].append(finish - begin)
            for stage, elapsed in sums.items():
                group["stages_s"][stage].append(elapsed)

    return [{
        "variant": variant, "action": action,
        "outcomes": group["outcomes"],
        "success_rate": group["outcomes"]["ok"] / sum(group["outcomes"].values()),
        "successful_cycle_time": metrics(group["cycles_s"]) if group["cycles_s"] else None,
        "successful_stage_times": {key: metrics(values)
                                   for key, values in sorted(group["stages_s"].items())},
    } for (variant, action), group in sorted(groups.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.csv), ensure_ascii=False, indent=2, allow_nan=False))
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
