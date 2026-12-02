"""Write a complete ROS1 diagnostic replay paced by the original sensor clocks."""

import argparse
from collections import Counter
from heapq import heappop, heappush
from pathlib import Path
import struct

from rosbags.rosbag1 import Reader, Writer


TOPICS = {"/cam0/color", "/cam0/depth", "/imu"}
REORDER_NS = 250_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    counts = Counter()
    previous_by_topic = {}
    with Reader(args.source) as source, Writer(args.output) as output:
        supported = [conn for conn in source.connections if conn.topic in TOPICS]
        if {conn.topic for conn in supported} != TOPICS:
            raise ValueError("Expected RGB, depth and IMU streams in source bag")
        links = {
            conn.id: output.add_connection(
                conn.topic, conn.msgtype, msgdef=conn.msgdef.data, md5sum=conn.digest
            )
            for conn in supported
        }
        # Use a large positive time origin for sensor headers relative to the bag.
        offset = None
        last_written = -1
        latest = -1
        pending = []

        def drain(through):
            nonlocal last_written
            while pending and pending[0][0] <= through:
                stamp, _, conn, payload = heappop(pending)
                if stamp < last_written:
                    raise ValueError("Sensor timestamp disorder exceeds reorder window")
                output.write(links[conn], stamp, payload)
                last_written = stamp

        for index, (conn, recorded, payload) in enumerate(
            source.messages(connections=supported)
        ):
            _, seconds, nanos = struct.unpack_from("<III", payload)
            capture = seconds * 1_000_000_000 + nanos
            if capture < previous_by_topic.get(conn.topic, 0):
                raise ValueError(f"Non-monotonic sensor clock on {conn.topic}")
            previous_by_topic[conn.topic] = capture
            if offset is None:
                offset = recorded - capture
            stamp = capture + offset
            latest = max(stamp, latest)
            heappush(pending, (stamp, index, conn.id, payload))
            counts[conn.topic] += 1
            drain(latest - REORDER_NS)
        drain(latest)
    print(dict(counts))


if __name__ == "__main__":
    main()
