#!/usr/bin/env python3
"""
arm_publisher.py

ROS 2 publisher streaming a Dual-Shoulder 5-Bar 4-joint trajectory to
`/joint_states`, publishing the continuous drawing pen trail to `/pen_trail`,
and visualizing live ultrasonic ToF trilateration rays from RX_L (-0.10, 0) m
and RX_R (+0.10, 0) m to `/ultrasonic_rays`.

Run on WSL2 / Ubuntu 24.04 + ROS 2 Jazzy via:
    ros2 launch path_simulation/launch/display_robot.launch.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker

# Dual-Shoulder 5-Bar parameters matching robot_arm.urdf (metres)
L1: float = 0.18
L2: float = 0.18
D_HALF: float = 0.05    # Right shoulder at (+0.05, 0), Left shoulder at (-0.05, 0)
RX_HALF: float = 0.10   # Ultrasonic RX_L at (-0.10, 0), RX_R at (+0.10, 0)


class PlanarArmPublisher(Node):
    def __init__(self) -> None:
        super().__init__("planar_arm_publisher")

        self.declare_parameter("trajectory_path", "outputs/trajectory_angles.npy")
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("start_delay_seconds", 2.0)
        self.declare_parameter("hold_seconds", 2.5)

        traj_path = Path(str(self.get_parameter("trajectory_path").value))
        rate_hz = float(self.get_parameter("publish_rate_hz").value)
        start_delay_seconds = float(self.get_parameter("start_delay_seconds").value)
        hold_seconds = float(self.get_parameter("hold_seconds").value)

        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.marker_pub = self.create_publisher(Marker, "/pen_trail", 10)
        self.ray_pub = self.create_publisher(Marker, "/ultrasonic_rays", 10)

        if not traj_path.exists():
            self.get_logger().error(
                f"Trajectory file '{traj_path}' not found! "
                "Generate one with `python3 -m path_simulation.ik_solver` first."
            )
            sys.exit(1)

        self.trajectory = np.load(traj_path)
        self.num_points = len(self.trajectory)
        self.start_delay_ticks = max(int(round(start_delay_seconds * max(rate_hz, 1.0))), 0)
        self.start_delay_counter = 0
        self.hold_ticks = max(int(round(hold_seconds * max(rate_hz, 1.0))), 0)
        self.hold_counter = 0
        self.get_logger().info(
            f"Loaded dual-shoulder 5-bar trajectory '{traj_path}' ({self.num_points} waypoints)."
        )

        self.idx = 0
        self.trail_points: list[Point] = []
        self.timer = self.create_timer(1.0 / max(rate_hz, 1.0), self.timer_callback)
        self.get_logger().info(f"{rate_hz:.1f} Hz control loop running on /joint_states ...")

    def timer_callback(self) -> None:
        q = self.trajectory[self.idx]
        now = self.get_clock().now().to_msg()

        joint_msg = JointState()
        joint_msg.header.stamp = now
        joint_msg.header.frame_id = "base_link"
        joint_msg.name = [
            "right_shoulder_joint",
            "right_elbow_joint",
            "left_shoulder_joint",
            "left_elbow_joint",
        ]
        joint_msg.position = [float(q[0]), float(q[1]), float(q[2]), float(q[3])]
        self.joint_pub.publish(joint_msg)

        # Dual-shoulder FK from right shoulder (+D_HALF, 0)
        x_tip = D_HALF + L1 * np.cos(q[0]) + L2 * np.cos(q[0] + q[1])
        y_tip = L1 * np.sin(q[0]) + L2 * np.sin(q[0] + q[1])

        in_warmup = self.start_delay_counter < self.start_delay_ticks
        if not in_warmup and self.hold_counter == 0:
            tip_pt = Point(x=float(x_tip), y=float(y_tip), z=0.0065)
            self.trail_points.append(tip_pt)

        trail = Marker()
        trail.header.stamp = now
        trail.header.frame_id = "base_link"
        trail.ns = "fourier_drawing"
        trail.id = 0
        trail.type = Marker.LINE_STRIP
        trail.action = Marker.ADD
        trail.scale.x = 0.0022
        trail.color.r = 0.08
        trail.color.g = 0.08
        trail.color.b = 0.12
        trail.color.a = 1.0
        trail.points = self.trail_points
        self.marker_pub.publish(trail)

        # Ultrasonic ToF rays from RX_L and RX_R to pen TX capsule
        rays = Marker()
        rays.header.stamp = now
        rays.header.frame_id = "base_link"
        rays.ns = "ultrasonic_tof"
        rays.id = 1
        rays.type = Marker.LINE_LIST
        rays.action = Marker.ADD
        rays.scale.x = 0.0015
        rays.color.r = 0.15
        rays.color.g = 0.72
        rays.color.b = 0.35
        rays.color.a = 0.65
        tx_pt = Point(x=float(x_tip), y=float(y_tip), z=0.024)
        rays.points = [
            Point(x=-RX_HALF, y=0.0, z=0.018),
            tx_pt,
            Point(x=RX_HALF, y=0.0, z=0.018),
            tx_pt,
        ]
        self.ray_pub.publish(rays)

        if in_warmup:
            self.start_delay_counter += 1
        elif self.idx + 1 < self.num_points:
            self.idx += 1
        elif self.hold_counter < self.hold_ticks:
            self.hold_counter += 1
        else:
            self.idx = 0
            self.hold_counter = 0
            self.trail_points.clear()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = PlanarArmPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()