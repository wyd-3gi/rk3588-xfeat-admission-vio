#!/usr/bin/env python3
"""Summarize actual end-to-end pose receipts and section timing."""
import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy/online"))
from audit_fixed_visual import read, summary  # noqa: E402
from score_fast_visual import score_pose  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("sequence", choices=("light1", "light6", "motion2"))
    parser.add_argument("--ground-truth", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    receipts = read(run / "receiver.csv")
    stages = {}
    for line in (run / "stats.csv").read_text().splitlines():
        row = line.split()
        if row and row[0] in {"frontend_time", "swo_time"}:
            stages[row[0]] = float(row[1])
    wait = [float(r["wait_ms"]) for r in read(run / "xfeat_online.csv") if r["admitted"] == "1"]
    report = {
        "sequence": args.sequence,
        "frontend_mean_ms": stages["frontend_time"],
        "sliding_mean_ms": stages["swo_time"],
        "admission_wait_p95_ms": statistics.quantiles(wait, n=100, method="inclusive")[94] if len(wait) > 1 else (wait[0] if wait else None),
        "fixed_visual": json.loads((run / "fixed_visual_audit.json").read_text()),
    }
    for stream, filename in (("corrected", "pose_latency.csv"), ("fast_visual", "fast_visual_timing.csv")):
        starts = {r["stamp_ns"]: int(r["rgb_received_ns"])
                  for r in read(run / filename) if r["status"] == "published"}
        matched = [r for r in receipts if r["stream"] == stream and r["stamp_ns"] in starts]
        ages = [(int(r["received_ns"]) - starts[r["stamp_ns"]]) / 1e6 for r in matched]
        if not ages or min(ages) < 0:
            raise ValueError(f"Invalid receipt clock or empty stream: {stream}")
        report[stream] = {
            "receipt_latency_ms": {**summary(ages), "mean": statistics.mean(ages)},
            "published": len(starts), "received": len(matched),
        }
        if args.ground_truth:
            report[stream]["trajectory"] = score_pose(
                run, stream, sorted(matched, key=lambda r: int(r["stamp_ns"])),
                args.sequence, args.ground_truth.resolve(),
            )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
