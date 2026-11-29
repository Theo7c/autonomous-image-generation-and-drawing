"""
ultrasonic.py

Physics & signal-processing model for the self-contained 40 Hz Ultrasonic
Time-of-Flight (ToF) pen localization subsystem:
  - Pen carriage carries desoldered TX capsule from HC-SR04 #0.
  - Base plate holds RX_L (HC-SR04 #1) at (-100, 0) mm and RX_R (HC-SR04 #2)
    at (+100, 0) mm.
  - ESP32 triggers all three boards simultaneously (GPIO 25) and timestamps
    ECHO interrupts on GPIO 26 (RX_L) and GPIO 27 (RX_R).
  - DS18B20 temperature sensor (GPIO 4) compensates speed of sound:
        c(T) = 331.3 + 0.606 * T  [m/s]
"""

from __future__ import annotations

import numpy as np

RX_HALF_SPAN_MM: float = 100.0  # RX_L = (-100, 0) mm, RX_R = (+100, 0) mm
DEFAULT_TEMP_C: float = 20.0
DEFAULT_FIXED_LATENCY_US: float = 15.0  # Calibrated trigger/comparator hardware latency


def speed_of_sound_mm_per_us(temp_c: float = DEFAULT_TEMP_C) -> float:
    """
    Returns temperature-compensated speed of sound in mm/microsecond:
        c(T) = (331.3 + 0.606 * T) * 1e-3  [mm/us]
    """
    c_m_per_s = 331.3 + 0.606 * float(temp_c)
    return c_m_per_s * 1e-3


def simulate_tof_measurements(
    xy_mm: np.ndarray,
    rx_half_span: float = RX_HALF_SPAN_MM,
    temp_c: float = DEFAULT_TEMP_C,
    fixed_latency_us: float = DEFAULT_FIXED_LATENCY_US,
    jitter_us: float = 3.0,
    outlier_prob: float = 0.02,
    outlier_extra_us: tuple[float, float] = (35.0, 120.0),
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulates raw one-way ultrasonic Time-of-Flight timestamps `(t_left_us, t_right_us)`
    measured at `RX_L = (-rx_half_span, 0)` and `RX_R = (+rx_half_span, 0)`.

    Args:
        xy_mm: True pen coordinate(s) of shape `(2,)` or `(N, 2)` in mm.
        rx_half_span: Half-baseline `b` in mm (default 100.0).
        temp_c: True ambient air temperature in Celsius.
        fixed_latency_us: Constant hardware trigger/echo offset in microseconds.
        jitter_us: Zero-mean Gaussian timing noise std dev in microseconds
            (3.0 us ≈ 1.0 mm range jitter at 20 °C).
        outlier_prob: Per-channel probability of a delayed multipath reflection spike.
        outlier_extra_us: Uniform range `(low, high)` of multipath delay spikes in us.
        rng: Optional NumPy Generator for reproducibility.

    Returns:
        Tuple `(t_left_us, t_right_us)` of matching scalar/1D shape.
    """
    pts = np.asarray(xy_mm, dtype=float)
    scalar = pts.ndim == 1
    if scalar:
        pts = pts[None, :]

    c = speed_of_sound_mm_per_us(temp_c)
    r_left = np.hypot(pts[:, 0] + rx_half_span, pts[:, 1])
    r_right = np.hypot(pts[:, 0] - rx_half_span, pts[:, 1])

    t_left = r_left / c + fixed_latency_us
    t_right = r_right / c + fixed_latency_us

    if rng is None:
        rng = np.random.default_rng()

    if jitter_us > 0.0:
        t_left = t_left + rng.normal(0.0, jitter_us, size=len(pts))
        t_right = t_right + rng.normal(0.0, jitter_us, size=len(pts))

    if outlier_prob > 0.0:
        mask_l = rng.random(len(pts)) < outlier_prob
        mask_r = rng.random(len(pts)) < outlier_prob
        if np.any(mask_l):
            t_left[mask_l] += rng.uniform(outlier_extra_us[0], outlier_extra_us[1], size=int(np.sum(mask_l)))
        if np.any(mask_r):
            t_right[mask_r] += rng.uniform(outlier_extra_us[0], outlier_extra_us[1], size=int(np.sum(mask_r)))

    if scalar:
        return float(t_left[0]), float(t_right[0])
    return t_left, t_right


def trilaterate_pen_position(
    t_left_us: np.ndarray | float,
    t_right_us: np.ndarray | float,
    rx_half_span: float = RX_HALF_SPAN_MM,
    temp_c: float = DEFAULT_TEMP_C,
    fixed_latency_us: float = DEFAULT_FIXED_LATENCY_US,
) -> tuple[np.ndarray, np.ndarray | bool]:
    """
    Algebraically recovers pen coordinates `(x, y)` in mm (in the +Y half-plane)
    from measured one-way ultrasonic ToF timestamps `(t_left_us, t_right_us)`:

        r_L = c(T) * (t_L - fixed_latency_us)
        r_R = c(T) * (t_R - fixed_latency_us)
        x   = (r_L^2 - r_R^2) / (4 * b)
        y   = sqrt(r_L^2 - (x + b)^2)

    Returns:
        Tuple of:
          - `xy_mm`: `(2,)` or `(N, 2)` array of estimated pen positions in mm.
          - `valid`: bool or boolean array indicating whether triangle inequality
            held (`r_L^2 >= (x + b)^2` and positive ranges).
    """
    scalar = np.ndim(t_left_us) == 0 and np.ndim(t_right_us) == 0
    tl = np.atleast_1d(np.asarray(t_left_us, dtype=float))
    tr = np.atleast_1d(np.asarray(t_right_us, dtype=float))

    c = speed_of_sound_mm_per_us(temp_c)
    r_l = c * (tl - fixed_latency_us)
    r_r = c * (tr - fixed_latency_us)

    x = (r_l ** 2 - r_r ** 2) / (4.0 * rx_half_span)
    y_sq = r_l ** 2 - (x + rx_half_span) ** 2
    valid = (r_l > 0.0) & (r_r > 0.0) & (y_sq >= 0.0)
    y = np.sqrt(np.maximum(0.0, y_sq))

    xy = np.column_stack((x, y))
    if scalar:
        return xy[0], bool(valid[0])
    return xy, valid
