#!/usr/bin/env python3
"""Audit a fixed 20 Hz cadence with fresh, independently measured visual poses."""

import argparse
from collections import Counter
import csv
from heapq import heappop, heappush
import json
import math
from pathlib import Path
import statistics


PERIOD_NS = 50_000_000


def best_phase(windows, begin, end, period=PERIOD_NS, center_band=False):
    """Find the exact best phase for coverage of ticks in [begin, end).

    Join half-open eligibility windows to count covered ticks. Measured results
    take positive time to compute, so each can cover at most one tick even
    with an inclusive deadline. The zero-cost bound may cover both endpoints.
    """
    changes = Counter({0: 0})
    base = 0

    def count_missing(lo, hi):
        nonlocal base
        full, tail = divmod(hi - lo, period)
        base += full
        if tail:
            start = (lo - begin) % period
            stop = start + tail
            changes[start] += 1
            if stop < period:
                changes[stop] -= 1
            elif stop > period:
                changes[0] += 1
                changes[stop - period] -= 1

    covered_to = begin
    for first, last in sorted(windows):
        if last <= covered_to or first >= end:
            continue
        if first > covered_to:
            count_missing(covered_to, first)
        covered_to = min(end, max(covered_to, last))
    count_missing(covered_to, end)

    if center_band:
        # The number of ticks can change independently of the missing count.
        changes[(end - begin) % period] += 0
    boundaries = sorted(changes)
    missing = base
    best = None
    for index, phase in enumerate(boundaries):
        missing += changes[phase]
        ticks = max(0, (end - 1 - begin - phase) // period + 1)
        width = 0
        if center_band:
            stop = boundaries[index + 1] if index + 1 < len(boundaries) else period
            width = stop - phase
            phase += (width - 1) // 2
        result = (missing, -ticks, -width, phase)
        if best is None or result < best:
            best = result
    return {
        "missed_slots": best[0],
        "total_slots": -best[1],
        "phase_offset_ns": best[3],
    }


def fixed_phase(windows, begin, end, phase, period=PERIOD_NS):
    """Consume at most one unique ready observation per fixed release tick."""
    arrivals = iter(sorted(windows))
    pending = next(arrivals, None)
    releases = []
    total = missed = 0
    for tick in range(begin + phase, end, period):
        total += 1
        while pending is not None and pending[0] <= tick:
            heappush(releases, pending[1])
            pending = next(arrivals, None)
        while releases and releases[0] <= tick:
            heappop(releases)
        if releases:
            heappop(releases)
        else:
            missed += 1
    return {"missed_slots": missed, "total_slots": total}


def timing(rows, clock, receiver, calibrate_phase_ns=0, phase_guard_ns=0):
    first = next(i for i, row in enumerate(rows) if row["status"] == "published")
    events = []
    for row in rows[first:]:
        received = int(row["rgb_received_ns"])
        stamp = int(row["stamp_ns"])
        base = stamp if clock == "sensor" else received
        finish = receiver.get(stamp)
        if row["status"] == "published" and finish is not None:
            ready = base + max(0, finish - received)
        else:
            ready = None
        events.append((base, ready))
    begin, end = events[0][0], events[-1][0] + 1
    ready = [
        (done, frame + PERIOD_NS + 1)
        for frame, done in events
        if done is not None and done <= frame + PERIOD_NS
    ]
    gaps = [(curr[0] - last[0]) / 1e6 for last, curr in zip(events, events[1:])]
    result = {
        "input_frames": len(events),
        "input_gap_p99_ms": statistics.quantiles(gaps, n=100, method="inclusive")[-1],
        "input_gap_max_ms": max(gaps),
        "input_gaps_over_50_ms": sum(gap > 50.0 for gap in gaps),
        "instant_perfect_solver": best_phase(
            [(t, t + PERIOD_NS + 1) for t, _ in events], begin, end
        ),
        "measured_visual_results": best_phase(ready, begin, end),
    }
    if calibrate_phase_ns:
        cutoff = min(begin + calibrate_phase_ns, end)
        guarded = [
            (first + phase_guard_ns, last - phase_guard_ns)
            for first, last in ready
            if last - first > 2 * phase_guard_ns
        ]
        phase = best_phase(guarded, begin, cutoff, center_band=True)["phase_offset_ns"]
        result["prefix_calibrated_phase"] = {
            "calibration_duration_ms": (cutoff - begin) / 1e6,
            "guard_ms": phase_guard_ns / 1e6,
            "phase_offset_ns": phase,
            **fixed_phase(ready, cutoff, end, (begin + phase - cutoff) % PERIOD_NS),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--calibrate-phase-s",
        type=float,
        default=0,
        help="Select phase on an initial prefix, then count misses on the remaining frames",
    )
    parser.add_argument(
        "--phase-guard-ms",
        type=float,
        default=0,
        help="Reserve time at both ends of windows during phase calibration",
    )
    args = parser.parse_args()
    if not math.isfinite(args.calibrate_phase_s) or args.calibrate_phase_s < 0:
        parser.error("--calibrate-phase-s must be finite and nonnegative")
    if not math.isfinite(args.phase_guard_ms) or not 0 <= args.phase_guard_ms < 25:
        parser.error("--phase-guard-ms must be in [0, 25)")
    if args.phase_guard_ms and not args.calibrate_phase_s:
        parser.error("--phase-guard-ms requires phase calibration")
    calibration = round(args.calibrate_phase_s * 1e9)
    guard = round(args.phase_guard_ms * 1e6)
    with (args.run / "fast_visual_timing.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (args.run / "receiver.csv").open() as stream:
        receiver = {
            int(row["stamp_ns"]): int(row["received_ns"])
            for row in csv.DictReader(stream)
            if row["stream"] == "fast_visual"
        }
    print(
        json.dumps(
            {
                "callback_clock": timing(
                    rows, "callback", receiver, calibration, guard
                ),
                "ideal_sensor_paced_projection": timing(
                    rows, "sensor", receiver, calibration, guard
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
