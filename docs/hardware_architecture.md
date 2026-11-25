# Dual-Shoulder 5-Bar Drawing Robot — Physical Hardware Architecture

This document captures the physical mechanical layout, electronics BOM, sensor wiring, and bring-up plan for the **2-DOF Dual-Shoulder 5-Bar Planar Parallel Drawing Robot** with **self-contained ultrasonic Time-of-Flight (ToF) pen localization**.

---

## 1. Dual-Shoulder 5-Bar Mechanical Layout

Moving from coaxial shoulders to two separate shoulder mounts transforms the robot into a true symmetric 5-bar planar parallel manipulator:

| Parameter | Symbol | Value | Notes |
| :--- | :---: | :---: | :--- |
| Left Shoulder Servo (STS3215 ID 2) | $S_L$ | $(-50.0,\; 0.0)\text{ mm}$ | Mounted at $(-d, 0)$ |
| Right Shoulder Servo (STS3215 ID 1) | $S_R$ | $(+50.0,\; 0.0)\text{ mm}$ | Mounted at $(+d, 0)$ |
| Base Link Length | $2d$ | $100.0\text{ mm}$ | Center-to-center motor shaft spacing |
| Upper Arm Lengths | $L_1$ | $180.0\text{ mm}$ | Coplanar horizontal layout |
| Forearm Lengths | $L_2$ | $180.0\text{ mm}$ | Slight Z-overlap only at distal pen hinge |
| Drawing Workspace (A4 Landscape) | $W \times H$ | $297.0 \times 210.0\text{ mm}$ | Centered at $x=0$, paper stops at $y = 115\text{ mm}$ (printable $y \in [135, 305]\text{ mm}$) |
| Ultrasonic Receiver Baseline | $2b$ | $200.0\text{ mm}$ | $\text{RX}_L = (-100, 0)\text{ mm}$, $\text{RX}_R = (+100, 0)\text{ mm}$ |

> **Singularity-Free Placement Note**: For $L_1 = L_2 = 180\text{ mm}$ and $d = 50\text{ mm}$, the two forearms become collinear ($180^\circ$ Type-II parallel singularity) along $y \approx 124.5\text{ mm}$ near $x = 0$. Positioning the A4 physical alignment stops at $y = 115\text{ mm}$ with a $20\text{ mm}$ printable margin ($x \in [-128.5, 128.5]\text{ mm}$, $y \in [135, 305]\text{ mm}$) keeps the entire drawing area strictly singularity-free (transmission angle $\in [55.9^\circ, 173.5^\circ]$, max reach $353.4\text{ mm} < 360\text{ mm}$) and guarantees unique closed-chain shoulder FK.

### Why Separate Shoulders Improve the Physical Build
- Eliminates tall vertical Z-stacking and coaxial shaft bearings.
- Reduces bending / cantilever torque on the servo output splines.
- Allows both upper arms to sit in the **exact same horizontal plane** without colliding, while only the two forearms overlap slightly at the distal pen hinge.
- **Kinematics**: Inverse kinematics solves the left chain relative to $(x + d, y)$ (elbow-left) and the right chain relative to $(x - d, y)$ (elbow-right). Closed-chain forward kinematics from the two actuated shoulder angles $(q_{R1}, q_{L1})$ recovers $(x, y)$ directly via circle-circle intersection of the two $L_2$ forearms.

---

## 2. Mechanical Hardware & Assembly

- **Baseboard & Paper Stops**: Rigid wooden or acrylic base plate holding both shoulder brackets at $(\pm 50, 0)\text{ mm}$, both ultrasonic RX mounts at $(\pm 100, 0)\text{ mm}$, and physical alignment stops for an A4 sheet ($297 \times 210\text{ mm}$) offset forward along $+Y$.
- **Passive Joints**: Two **F685ZZ** flanged ball bearings pressed back-to-back into each passive elbow and the shared distal pen carriage for zero-play planar rotation.
- **Pen Z-Compliance Carriage**: $3\text{ mm}$ steel guide rod (holding the pen) sliding inside a $4\text{ mm}$ OD brass tube with a light compression spring ($\sim 5\text{ mm}$ vertical travel) to maintain steady nib contact pressure across uneven paper.

---

## 3. Electronics & Self-Contained Sensing (All PCBs on Base)

All heavy PCBs remain stationary on the base plate so the moving linkage stays lightweight and fast:

### Actuators & Encoders
- **2× Feetech STS3215** serial bus servos ($12\text{ V}$, $\ge 3\text{ A}$ DC supply via **Waveshare Bus Servo Adapter A**).
- Built-in **12-bit magnetic encoders** ($4096\text{ ticks/rev} \approx 0.088^\circ\text{ resolution}$) provide **50–100 Hz** joint angle feedback over UART.

### Self-Contained Ultrasonic ToF Trilateration (40 Hz Absolute Pen Position)
- All **3× HC-SR04** PCBs stay mounted on the stationary base plate (powered by $5\text{ V}$).
- Desolder the `'T'` (TX) piezo capsule from **HC-SR04 #0** and mount it on the pen carriage facing back toward the base, wired via twisted **30 AWG ultra-flexible silicone wire**.
- Mount **HC-SR04 #1 ($\text{RX}_L$)** at $(-100, 0)\text{ mm}$ and **HC-SR04 #2 ($\text{RX}_R$)** at $(+100, 0)\text{ mm}$ with their TX capsules removed or taped off.

### Microcontroller, Level Shifting & Temperature Compensation

| Component | ESP32-DevKitC Pin | Voltage / Conditioning | Purpose |
| :--- | :---: | :---: | :--- |
| HC-SR04 #0, #1, #2 `TRIG` (parallel) | `GPIO 25` | 3.3V logic out (triggers HC-SR04) | Simultaneous ultrasonic ping trigger |
| HC-SR04 #1 ($\text{RX}_L$) `ECHO` | `GPIO 26` | $1\text{ k}\Omega / 2\text{ k}\Omega$ divider ($5\text{ V} \to 3.3\text{ V}$) | Hardware interrupt rising/falling timestamp |
| HC-SR04 #2 ($\text{RX}_R$) `ECHO` | `GPIO 27` | $1\text{ k}\Omega / 2\text{ k}\Omega$ divider ($5\text{ V} \to 3.3\text{ V}$) | Hardware interrupt rising/falling timestamp |
| DS18B20 Temperature Sensor | `GPIO 4` | 3.3V + $4.7\text{ k}\Omega$ pull-up | Ambient temperature $T$ for speed of sound |

### Ultrasonic Trilateration Equations
Temperature-compensated speed of sound:
$$c(T) = 331.3 + 0.606 \cdot T \quad [\text{m/s}]$$

Converting one-way travel times $(t_L, t_R)$ (after subtracting calibrated `FIXED_LATENCY_US`) to ranges $r_L = c \cdot t_L$ and $r_R = c \cdot t_R$ from receivers at $(\pm b, 0)$ with $b = 100\text{ mm}$:
$$x = \frac{r_L^2 - r_R^2}{4b}, \qquad y = \sqrt{\max\!\left(0,\; r_L^2 - (x + b)^2\right)}$$

---

## 4. Hardware Bring-Up Checklist

1. **Power & Level-Shift Audit**: Verify $12\text{ V}$ motor rail vs. $5\text{ V}/3.3\text{ V}$ logic isolation (common ground only) and test both $1\text{ k}\Omega / 2\text{ k}\Omega$ ECHO voltage dividers before connecting the ESP32.
2. **Ultrasonic Latency Calibration**: Place the pen TX capsule at a known ruler position $(x, y)$ and calibrate `FIXED_LATENCY_US` against the true geometric ranges $(r_L, r_R)$.
3. **Servo Zeroing**: Assign bus IDs (`Right = 1`, `Left = 2`), command midpoint (`2048` ticks), and attach upper arms parallel to the X-axis.
4. **Kinematics Dry Run**: Run [`path_simulation/ik_solver.py`](../path_simulation/ik_solver.py) with `d = 50.0 mm` and verify a pen-up dry test across the A4 bounds.
5. **Closed-Loop Sensor Fusion**: Fuse 100 Hz encoder FK + 40 Hz ultrasonic trilateration in the multi-rate Kalman Filter + feedforward PID controller ([`path_simulation/trajectory_sim.py`](../path_simulation/trajectory_sim.py)) and execute the first ink drawing.
