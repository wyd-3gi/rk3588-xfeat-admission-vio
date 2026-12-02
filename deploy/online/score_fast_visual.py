#!/usr/bin/env python3
"""Score a board replay with the experimental single-frame pose output."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics
import subprocess
import sys


def timings(values):
    if len(values) < 2:
        return {"count": len(values)}
    return {"count": len(values), "median": statistics.median(values),
            "p99": statistics.quantiles(values, n=100, method="inclusive")[-1],
            "max": max(values)}


def rate(stamps, begin, end):
    if end <= begin:
        return None
    stamps = sorted(stamps)
    gaps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
    return {"poses": len(stamps), "hz": len(stamps) * 1e9 / (end - begin),
            "output_gap_ms": timings(gaps)}


def score_pose(run, stream, rows, sequence, ground_truth):
    if len(rows) < 3:
        return None
    trajectory = run / (stream + ".tum")
    with trajectory.open("w") as out:
        for row in rows:
            sec, ns = divmod(int(row["stamp_ns"]), 10**9)
            pose = " ".join(row[k] for k in ("x", "y", "z", "qx", "qy", "qz", "qw"))
            out.write(f"{sec}.{ns:09d} {pose}\n")
    scorer = Path(__file__).resolve().parents[2] / "tools/scoring/eval_openloris.py"
    result = subprocess.check_output(
        [sys.executable, str(scorer), "--input", str(trajectory), "--scene", sequence,
         "--gt-file", str(ground_truth), "--align", "se3", "--start-offset", "0",
         "--cr-span", "gt", "--ate-thresh", "1.0", "--no-to-base-link", "--format", "csv"],
        text=True)
    result = next(csv.DictReader(result.splitlines()))
    return {key: float(result[key]) for key in ("ate_rmse_all_m", "cr", "temporal_coverage")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("sequence")
    parser.add_argument("truth", type=Path)
    parser.add_argument("--window", nargs=2, type=float, metavar=("START_S", "END_S"))
    args = parser.parse_args()
    with (args.run / "fast_visual_timing.csv").open() as stream:
        events = list(csv.DictReader(stream))
    with (args.run / "receiver.csv").open() as stream:
        received = list(csv.DictReader(stream))
    published = [r for r in events if r["status"] == "published"]
    arrivals = {int(r["stamp_ns"]): int(r["rgb_received_ns"]) for r in published}
    processing = {int(r["stamp_ns"]): (int(r["finished_ns"]) - int(r["rgb_received_ns"])) / 1e6
                  for r in published}
    elapsed = [(int(r["finished_ns"]) - int(r["solver_start_ns"])) / 1e6
               for r in events if r["status"] in ("published", "rejected", "few_points")]
    begin, end = int(events[0]["stamp_ns"]), int(events[-1]["stamp_ns"])
    streams = {kind: sorted([r for r in received if r["stream"] == kind],
                            key=lambda r: int(r["stamp_ns"]))
               for kind in ("fast_visual", "corrected")}
    fast = streams["fast_visual"]
    received_latency = {int(r["stamp_ns"]): (int(r["received_ns"]) - arrivals[int(r["stamp_ns"])]) / 1e6
                        for r in fast if int(r["stamp_ns"]) in arrivals}
    on_time = sorted(stamp for stamp, ms in processing.items() if ms <= 50)
    received_on_time = sorted(stamp for stamp, ms in received_latency.items() if ms <= 50)
    receive_times = sorted(int(r["received_ns"]) for r in fast)
    second = 10**9
    eligible_start = int(published[0]["stamp_ns"]) if published else end
    one_second = Counter((stamp - eligible_start) // second for stamp in on_time)
    window_counts = [one_second[k] for k in range((end - eligible_start) // second)]
    report = {
        "sequence": args.sequence, "input_frames": len(events), "outcomes": Counter(r["status"] for r in events),
        "published_by_source": Counter(r.get("source", "points") for r in published),
        "published": rate(processing, begin, end), "published_within_50_ms": rate(on_time, begin, end),
        "received_within_50_ms": rate(received_on_time, begin, end),
        "publish_latency_ms": timings(list(processing.values())),
        "receiver_latency_ms": timings(list(received_latency.values())),
        "receiver_gap_ms": timings([(b - a) / 1e6 for a, b in zip(receive_times, receive_times[1:])]),
        "solver_ms": timings(elapsed),
        "first_output_after_capture_start_s": (eligible_start - begin) / 1e9,
        "first_output_after_first_callback_ms": ((int(published[0]["finished_ns"]) -
                                                  int(events[0]["rgb_received_ns"])) / 1e6
                                                 if published else None),
        "whole_seconds_after_first_output_below_20": sum(n < 20 for n in window_counts),
        "whole_seconds_after_first_output": len(window_counts),
        "min_one_second_on_time_count": min(window_counts) if window_counts else None,
        "visual_scores": {kind: score_pose(args.run, kind, rows, args.sequence, args.truth)
                          for kind, rows in streams.items()},
    }
    if args.window:
        a, b = (begin + round(sec * second) for sec in args.window)
        selected = [r for r in events if a <= int(r["stamp_ns"]) < b]
        report["window"] = {
            "bounds_s": args.window, "input_frames": len(selected),
            "outcomes": Counter(r["status"] for r in selected),
            "on_time": rate([stamp for stamp in on_time if a <= stamp < b], a, b),
            "published_by_source": Counter(r.get("source", "points") for r in selected
                                           if r["status"] == "published"),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
