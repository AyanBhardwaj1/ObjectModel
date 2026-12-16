#!/usr/bin/env python3
"""Publish one task's JointTrajectory from `objectmodel plan --ros2` output (needs a ROS 2 install).

    objectmodel plan kitchen_cabinet --ros2 --out plan_ros2.json
    python3 scripts/ros2_publish.py plan_ros2.json --task door --topic /arm_controller/joint_trajectory

Publishes the base pose on /objectmodel/base_pose and the handle path on /objectmodel/handle_path as well,
then exits. Not exercised in CI: ObjectModel itself does not depend on ROS 2.
"""
import argparse
import json
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rosidl_runtime_py.set_message_fields import set_message_fields
from trajectory_msgs.msg import JointTrajectory


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plan", help="JSON written by `objectmodel plan --ros2 --out`")
    ap.add_argument("--task", help="part name (default: the first task)")
    ap.add_argument("--topic", default="/joint_trajectory")
    a = ap.parse_args()
    tasks = json.load(open(a.plan))["tasks"]
    task = next((t for t in tasks if t["part"] == a.task), None) if a.task else tasks[0]
    if task is None:
        raise SystemExit(f"no task for part {a.task!r}; parts: {', '.join(t['part'] for t in tasks)}")

    rclpy.init()
    node = rclpy.create_node("objectmodel_plan")
    out = [(JointTrajectory, a.topic, task["joint_trajectory"]),
           (PoseStamped, "/objectmodel/base_pose", task["base_pose"]),
           (Path, "/objectmodel/handle_path", task["handle_path"])]
    for kind, topic, fields in out:
        msg = kind()
        set_message_fields(msg, fields)
        if hasattr(msg, "header"):
            msg.header.stamp = node.get_clock().now().to_msg()
        node.create_publisher(kind, topic, 1).publish(msg)
        node.get_logger().info(f"published {kind.__name__} on {topic}")
    time.sleep(0.5)  # let the messages leave before shutting down
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
