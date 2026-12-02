"""Verify board receipts against actual fixed-period visual publisher slots."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

from audit_visual_cadence import PERIOD_NS


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def summary(values):
    if not values:
        return None
    return {
        "median": statistics.median(values),
        "p99": statistics.quantiles(values, n=100, method="inclusive")[-1]
        if len(values) > 1
        else values[0],
        "max": max(values),
    }


def audit(frames, ticks, receipts):
    sources = {
        int(frame["stamp_ns"]): frame
        for frame in frames
        if frame["status"] == "published"
    }
    input_times = [int(frame["rgb_received_ns"]) for frame in frames]
    if not input_times:
        raise ValueError("No RGB input recorded")
    first_input, last_input = min(input_times), max(input_times)
    used = set()
    failure = Counter()
    events = []
    missed_ticks = []
    previous = None
    total = 0
    for row in ticks:
        tick = int(row["tick_ns"])
        if tick > last_input:
            break
        if previous is not None and tick != previous + PERIOD_NS:
            raise ValueError("Nonconsecutive fixed-publisher ticks")
        previous = tick
        total += 1
        if row["status"] != "published":
            failure["no_ready_observation"] += 1
            missed_ticks.append(tick)
            continue
        stamp = int(row["stamp_ns"])
        dispatched, received, ready = [
            int(row[name]) for name in ("publish_ns", "rgb_received_ns", "ready_ns")
        ]
        src = sources.get(stamp)
        if stamp in used:
            failure["repeated_sensor_stamp"] += 1
        elif src is None or received != int(src["rgb_received_ns"]):
            failure["unverified_visual_source"] += 1
        elif not received <= ready <= tick <= dispatched:
            failure["invalid_publisher_timestamps"] += 1
        elif len(rx := receipts.get(stamp, [])) != 1:
            failure["missing_or_duplicate_receipt"] += 1
        elif not dispatched <= rx[0] < tick + PERIOD_NS or rx[0] - received > PERIOD_NS:
            failure["late_receipt"] += 1
        else:
            events.append((rx[0], (rx[0] - received) / 1e6, (dispatched - tick) / 1e6))
            used.add(stamp)
            continue
        missed_ticks.append(tick)
        used.add(stamp)
    if not total:
        raise ValueError("Replay ended before the fixed publisher started")
    if previous + PERIOD_NS <= last_input:
        raise ValueError("Missing fixed-publisher timing before the final RGB input")
    missed_runs = []
    for tick in missed_ticks:
        offset = tick - first_input
        if missed_runs and offset == missed_runs[-1]["last_ns"] + PERIOD_NS:
            missed_runs[-1]["last_ns"] = offset
            missed_runs[-1]["slots"] += 1
        else:
            missed_runs.append({"first_ns": offset, "last_ns": offset, "slots": 1})
    return {
        "total_slots": total,
        "verified_slots": len(events),
        "missed_slots": total - len(events),
        "failure": failure,
        "missed_runs_since_first_rgb": missed_runs,
        "receipt_latency_ms": summary([event[1] for event in events]),
        "dispatch_slip_ms": summary([event[2] for event in events]),
        "receive_interval_ms": summary(
            [(second[0] - first[0]) / 1e6 for first, second in zip(events, events[1:])]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    receipts = {}
    for row in read(args.run / "receiver.csv"):
        if row["stream"] == "fixed_visual":
            receipts.setdefault(int(row["stamp_ns"]), []).append(
                int(row["received_ns"])
            )
    print(
        json.dumps(
            audit(
                read(args.run / "fast_visual_timing.csv"),
                read(args.run / "fixed_visual_timing.csv"),
                receipts,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
