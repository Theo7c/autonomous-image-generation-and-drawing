"""
path_simulation
---------------
Dual-shoulder 5-bar planar parallel manipulator kinematics, HC-SR04 ultrasonic
Time-of-Flight trilateration, multi-rate (100 Hz encoder FK + 40 Hz ultrasonic)
Kalman + feedforward PID simulation, pure-Python 5-bar animation visualizer,
and ROS 2 / RViz2 URDF & publisher tooling.
"""

from importlib import import_module

_EXPORTS = {
    "L1_MM": (".ik_solver", "L1_MM"),
    "L2_MM": (".ik_solver", "L2_MM"),
    "SHOULDER_HALF_SPAN_MM": (".ik_solver", "SHOULDER_HALF_SPAN_MM"),
    "A4_WIDTH_MM": (".ik_solver", "A4_WIDTH_MM"),
    "A4_HEIGHT_MM": (".ik_solver", "A4_HEIGHT_MM"),
    "STS3215_TICKS_PER_REV": (".ik_solver", "STS3215_TICKS_PER_REV"),
    "angle_to_sts3215_ticks": (".ik_solver", "angle_to_sts3215_ticks"),
    "sts3215_ticks_to_angle": (".ik_solver", "sts3215_ticks_to_angle"),
    "map_path_to_workspace": (".ik_solver", "map_path_to_workspace"),
    "solve_dual_shoulder_ik": (".ik_solver", "solve_dual_shoulder_ik"),
    "forward_kinematics_chains": (".ik_solver", "forward_kinematics_chains"),
    "forward_kinematics_5bar_from_shoulders": (".ik_solver", "forward_kinematics_5bar_from_shoulders"),
    "RX_HALF_SPAN_MM": (".ultrasonic", "RX_HALF_SPAN_MM"),
    "DEFAULT_FIXED_LATENCY_US": (".ultrasonic", "DEFAULT_FIXED_LATENCY_US"),
    "speed_of_sound_mm_per_us": (".ultrasonic", "speed_of_sound_mm_per_us"),
    "simulate_tof_measurements": (".ultrasonic", "simulate_tof_measurements"),
    "trilaterate_pen_position": (".ultrasonic", "trilaterate_pen_position"),
    "run_sensor_fusion_simulation": (".trajectory_sim", "run_sensor_fusion_simulation"),
    "optimize_gains": (".trajectory_sim", "optimize_gains"),
    "plot_five_bar_snapshot": (".visualizer", "plot_five_bar_snapshot"),
    "animate_five_bar_drawing": (".visualizer", "animate_five_bar_drawing"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        mod = import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
