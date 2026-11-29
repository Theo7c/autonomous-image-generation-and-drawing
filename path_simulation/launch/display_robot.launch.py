"""
display_robot.launch.py

Single-command ROS 2 launch file (tested layout for Ubuntu 24.04 / WSL2 + ROS 2 Jazzy)
that starts:
  1. `robot_state_publisher` loaded with `path_simulation/robot_arm.urdf`
  2. `arm_publisher.py` streaming `/joint_states`, `/pen_trail`, and `/ultrasonic_rays`
  3. `rviz2` for live 3D visualization

Usage:
    ros2 launch path_simulation/launch/display_robot.launch.py \
        trajectory_path:=outputs/trajectory_angles.npy
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    sim_dir = Path(__file__).resolve().parent.parent
    urdf_path = sim_dir / "robot_arm.urdf"
    rviz_config = sim_dir / "rviz" / "drawing_robot.rviz"
    publisher_script = sim_dir / "arm_publisher.py"
    robot_description = urdf_path.read_text(encoding="utf-8")

    traj_arg = DeclareLaunchArgument(
        "trajectory_path",
        default_value="outputs/trajectory_angles.npy",
        description="Path to 4-joint dual-shoulder trajectory `.npy` file.",
    )
    rate_arg = DeclareLaunchArgument(
        "publish_rate_hz",
        default_value="50.0",
        description="Joint state streaming rate in Hz.",
    )
    delay_arg = DeclareLaunchArgument(
        "start_delay_seconds",
        default_value="2.0",
        description="Warmup delay in seconds at the initial pose before drawing starts.",
    )
    hold_arg = DeclareLaunchArgument(
        "hold_seconds",
        default_value="2.5",
        description="Seconds to hold the completed drawing before resetting.",
    )

    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[{"robot_description": robot_description}],
        output="screen",
    )

    arm_pub_proc = ExecuteProcess(
        cmd=[
            "python3",
            str(publisher_script),
            "--ros-args",
            "-p",
            ["trajectory_path:=", LaunchConfiguration("trajectory_path")],
            "-p",
            ["publish_rate_hz:=", LaunchConfiguration("publish_rate_hz")],
            "-p",
            ["start_delay_seconds:=", LaunchConfiguration("start_delay_seconds")],
            "-p",
            ["hold_seconds:=", LaunchConfiguration("hold_seconds")],
        ],
        output="screen",
    )

    rviz_args = ["-d", str(rviz_config)] if rviz_config.exists() else []
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=rviz_args,
        output="screen",
    )

    return LaunchDescription(
        [traj_arg, rate_arg, delay_arg, hold_arg, rsp_node, arm_pub_proc, rviz_node]
    )
