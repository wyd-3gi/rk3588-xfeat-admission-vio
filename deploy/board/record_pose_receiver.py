#!/usr/bin/env python3
"""Record SVIO pose streams with the board's monotonic clock."""

import argparse
import csv
import threading
import time

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
import rospy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node_namespace")
    parser.add_argument("output")
    parser.add_argument("--fast-visual", action="store_true")
    parser.add_argument("--fixed-visual", action="store_true")
    args = parser.parse_args()
    namespace = "/" + args.node_namespace.strip("/")
    rospy.init_node("svio_pose_receiver", anonymous=True)
    lock = threading.Lock()
    with open(args.output, "w", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(("stream", "stamp_ns", "received_ns", "x", "y", "z", "qx", "qy", "qz", "qw"))

        def record(kind, msg, pose, now):
            stamp = msg.header.stamp.to_nsec()
            p, q = pose.position, pose.orientation
            with lock:
                writer.writerow((kind, stamp, now, p.x, p.y, p.z, q.x, q.y, q.z, q.w))

        def corrected(msg):
            record("corrected", msg, msg.pose.pose, time.monotonic_ns())

        def predicted(msg):
            record("predicted", msg, msg.pose, time.monotonic_ns())

        rospy.Subscriber(namespace + "/odometry", Odometry, corrected, queue_size=30, tcp_nodelay=True)
        rospy.Subscriber(namespace + "/predicted_pose", PoseStamped, predicted, queue_size=30, tcp_nodelay=True)
        if args.fast_visual:
            rospy.Subscriber(namespace + "/fast_visual_pose", PoseStamped,
                             lambda msg: record("fast_visual", msg, msg.pose, time.monotonic_ns()),
                             queue_size=30, tcp_nodelay=True)
        if args.fixed_visual:
            rospy.Subscriber(namespace + "/fixed_visual_pose", PoseStamped,
                             lambda msg: record("fixed_visual", msg, msg.pose, time.monotonic_ns()),
                             queue_size=30, tcp_nodelay=True)
        rospy.spin()


if __name__ == "__main__":
    main()
