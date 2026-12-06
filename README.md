<div align="center">

# Autonomous One-Line Drawing Generation & Dual-Shoulder 5-Bar Drawing Robot

**Computational Geometry · Cross-Domain ML $K$-Selection · 5-Bar Parallel Robotics & Sensor Fusion**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![ROS 2 Jazzy](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)](path_simulation/launch/display_robot.launch.py)
[![Tests: 11 Passing](https://img.shields.io/badge/Tests-11%20Passing-2ea44f)](tests/)
[![Dataset: 720 Sketches](https://img.shields.io/badge/Dataset-720%20Sketches%20%7C%203%2C600%20K--Variants-8957e5)](data/k_selection_model/cross_domain_benchmark.json)
[![Fused RMSE: 2.07 mm](https://img.shields.io/badge/5--Bar%20Fused%20RMSE-2.07%20mm%20(%E2%88%9262.2%25)-0ea5e9)](docs/hardware_architecture.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b)](LICENSE)

<br/>

<img src="docs/assets/rviz2_full_simulation.gif" width="84%" alt="Live ROS 2 Jazzy + RViz2 Dual-Shoulder 5-Bar Drawing Simulation" />

<em>Live ROS 2 Jazzy + RViz2 3D simulation of the Dual-Shoulder 5-Bar robot tracing a Fourier-smoothed one-line portrait with real-time ultrasonic ToF localization rays (<a href="docs/assets/rviz2_full_simulation.mp4">full 1200×900 30 fps MP4</a>).</em>

<br/><br/>

[Architecture](#system-architecture) · [One-Line & Canny Mode](#1-graph-theoretic-canny--fourier-one-line-generation-path_generation) · [ML K-Selection](#2-multi-domain-sketch-dataset-gemini-judging--k-regression-k_selection) · [5-Bar Robotics](#3-dual-shoulder-5-bar-linkage--ultrasonic-encoder-sensor-fusion-path_simulation) · [Quickstart](#quickstart) · [ROS 2 / RViz2](#interactive-3d-rviz2-visualization-ros-2-jazzy--wsl2-or-docker) · [Docs](#references--documentation)

</div>

---

An end-to-end computational geometry, machine learning, and robotics pipeline that converts arbitrary sketches, photos, and logos into smooth, unbroken single-line trajectories and executes them on a **2-DOF Dual-Shoulder 5-Bar Planar Parallel Drawing Robot** localized by **100 Hz magnetic encoder forward kinematics + 40 Hz ultrasonic Time-of-Flight (ToF) trilateration**.

> **Research Report (PDF):** Built upon university research — [**Continuous Line Drawing via Graph Routing, Fourier Descriptors, and Aesthetic Optimisation (`docs/continuous_line_drawing_report.pdf`)**](docs/continuous_line_drawing_report.pdf) — and extended with optional **Canny edge detection** for shaded photos/logos, dual-domain **Quick, Draw! + TU-Berlin** dataset generation (`720` sketches / `3,600` $K$-variants), **Gemini 1–100 multimodal aesthetic judging**, strict 60/20/20 cross-domain ML $K$-selection, and full closed-loop 5-bar robotics simulation & ROS 2 / RViz2 integration.
>
> **Key Documentation:** [Research Paper (PDF)](docs/continuous_line_drawing_report.pdf) · [5-Bar Hardware & Ultrasonic Spec](docs/hardware_architecture.md) · [Cross-Domain ML Benchmark (JSON)](data/k_selection_model/cross_domain_benchmark.json)

---

## At a Glance

| Subsystem | Package | Core Method | Headline Result |
| :--- | :--- | :--- | :--- |
| **One-Line Vectorisation** | `path_generation/` | Lee thinning, Rutovitz CN, Double MST, Chinese Postman, DFT truncation | Scale-invariant continuous Eulerian tour + $O(N\log N)$ Hausdorff & smoothness metrics |
| **Photo / Logo Mode** | `path_generation/` | Bilateral filter (`d=7`) + median auto-Canny + contour pruning (`--use-canny`) | Clean single-line contours from shaded photos & multi-tone logos |
| **ML $K$-Selection** | `k_selection/` | 43 pre-Fourier features + Gemini 1–100 judge (`720` QD & TU-Berlin sketches) | **Test $R^2 = 0.564$** combined (`0.648` TU-Berlin), **94.4%** within $\pm 1$ $K$-bin |
| **5-Bar Robot & Fusion** | `path_simulation/` | Singularity-free A4 5-bar IK/FK + 6-state multi-rate KF (100 Hz Enc + 40 Hz ToF) | **2.07 mm RMSE** vs. 5.48 mm open-loop IK (**62.2% error reduction**) |

---

## System Architecture

```mermaid
flowchart LR
    subgraph In["1. Sketch & Image Input"]
        A1["Local Raster Sketch<br/>(PNG / JPG)"]
        A2["Google Quick, Draw! &<br/>TU-Berlin (NDJSON / Parquet)"]
        A3["Shaded Photo / Logo<br/>(--use-canny)"]
    end

    subgraph Gen["2. One-Line Generation (path_generation/)"]
        B1["Step 1: Binarise or Canny Edges,<br/>Lee Thinning, Rutovitz CN, RDP & Prune"]
        B2["Step 2: Sharp-Corner Split &<br/>Double MST Bridging"]
        B3["Step 3: Chinese Postman &<br/>Min-Angle Fleury Euler Tour"]
        B4["Step 4-5: Uniform Resample (N=10k),<br/>DFT Truncation (K) & Metrics"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph ML["3. ML K-Selection (k_selection/)"]
        C1["Pre-Fourier Feature Extraction<br/>(43 topological, geometric<br/>& spectral descriptors)"]
        C2["5-Variant K-Sweep<br/>(K = 15, 35, 75, 150, 300<br/>+ Percentile Anchors)"]
        C3["Gemini Free-Tier Judge<br/>(Randomized A-E,<br/>1-100 Quality Scores)"]
        C4["Regression Model<br/>(Score Surface f(X,K) -> 1..100<br/>& Direct Best-K)"]
        C1 --> C3
        C2 --> C3 --> C4
    end

    subgraph Rob["4. 5-Bar Robot & Sensor Fusion (path_simulation/)"]
        D1["Singularity-Free A4 Mapping<br/>& Dual-Shoulder 5-Bar IK/FK"]
        D2["6-State Bias-Observing KF + PID<br/>100 Hz STS3215 Encoder FK +<br/>40 Hz HC-SR04 Ultrasonic ToF"]
        D3["Pure-Python Animator (GIF/PNG)<br/>& ROS 2 Jazzy + RViz2 Launch"]
        D1 --> D2 --> D3
    end

    A1 --> B1
    A2 --> B1
    A3 --> B1
    B3 --> C1
    B3 --> C2
    B4 --> D1
    C4 -.->|"Predicted K*"| B4
```

---

## Key Technical Highlights

### 1. Graph-Theoretic, Canny & Fourier One-Line Generation (`path_generation/`)
- **Medial-Axis Vectorisation**: Scale-invariant binarisation, Lee's topology-preserving thinning, Rutovitz crossing-number ($X(p)$) junction/endpoint clustering, Ramer–Douglas–Peucker decimation ($\varepsilon = 0.001 D$), close-junction contraction, and whisker pruning.
- **Parity-Aware Double MST Bridging**: Sharp-corner ($\ge 65^\circ$) and long-edge ($L_{\max} = 0.05 D$) subdivision followed by two-pass Kruskal MST with dynamic degree-parity and crossing penalties, plus exact T-join parity and cycle pruning.
- **Continuous Routing & DFT Smoothing**: Chinese Postman minimum-weight matching (Edmonds' blossom algorithm) + modified minimum-deflection Fleury Eulerian circuit, uniformly resampled ($N = 10{,}000$) into complex coordinates $z_n = x_n + i y_n$ and smoothed via symmetric low-pass DFT truncation.
- **Quantitative Evaluation**: $O(N \log N)$ `cKDTree` normalised two-way Hausdorff accuracy ($d_{\text{norm}} \in [0, 1]$) and discrete interior turning-angle smoothness ($S \in [0, 1]$).
- Full mathematical formulation & 42-participant survey evaluation: [**`docs/continuous_line_drawing_report.pdf`**](docs/continuous_line_drawing_report.pdf).

#### Optional Canny Edge Mode (Photos & Logos)
Standard grayscale thresholding blobs out smooth gradients in photographs and shaded logos. Passing `--use-canny` (or `use_canny=True` in `load_and_scale_image` / `build_graph_from_image`) activates an OpenCV pre-processing pipeline: edge-preserving bilateral filtering (`d=7`, `sigmaColor=50`, `sigmaSpace=50`), automatic median-based Canny hysteresis thresholds (`0.66 × med` / `1.33 × med`, overridable via `--canny-low` / `--canny-high`), 3×3 morphological closing to bridge 1 px gaps, and contour arc-length pruning before medial-axis tracing.

<p align="center">
  <img src="docs/assets/canny_photo_demo.png" width="95%" alt="Optional Canny Edge Mode: Shaded Raster Image to Continuous One-Line Trajectory" />
</p>

---

### 2. Multi-Domain Sketch Dataset, Gemini Judging & $K$-Regression (`k_selection/`)
- **Dual-Domain Sketch Ingestion**: Streams recognized 20-second doodles from **Google Quick, Draw!** (`60` categories × `6` strata = `360` sketches) and detailed untimed human sketches from **TU-Berlin** (`60` categories × `6` strata = `360` sketches via [`tuberlin_loader.py`](k_selection/tuberlin_loader.py)) — **720 total sketches (`3,600` $K$-variants)**.
- **43 Pre-Fourier Features**: Extracts scale-invariant raster, base-graph ($C, |V|, |E|$, cyclomatic number, endpoints, junctions), subdivision/bridging (sharp-corner density, bridge ratio), Eulerian routing (tortuosity $L/D$, CPP doubling overhead, RMS/acute turning angles), and pre-truncation Parseval spectral energy features ($K_{90}, K_{95}, K_{99}$, spectral centroid & entropy).
- **Anti-Bias Gemini Judge ([`gemini_judge.py`](k_selection/gemini_judge.py))**: Evaluates 5 Fourier reconstructions alongside the original sketch in a single multimodal API call, cycling across calibrated Flash models (`gemini-3.8-flash` through `gemini-3.5-flash`, `±1.1 pt` cross-model agreement), shuffling candidates into neutral slots `Option A–E`, enforcing strict JSON `1–100` scoring, `.env` loading, per-model RPM pacing (`4 RPM/model`), and incremental JSONL checkpoint resume.
- **Strict 60/20/20 Train / Validation / Held-Out Test Cross-Domain Benchmark ([`benchmark_datasets.py`](k_selection/benchmark_datasets.py))**: Splits each domain strictly by `sketch_id` (stratified by `best_k`) into **60% Train / 20% Validation (model selection only) / 20% Untouched Held-Out Test**:

| Trained On (Selected Model) | Quick, Draw! Test (`72` sketches) | TU-Berlin Test (`72` sketches) | Combined Test (`144` sketches) |
| :--- | :--- | :--- | :--- |
| **Quick, Draw! Only** (`extratrees_leaf2`) | $R^2 = 0.470$ · MAE `6.14`<br/>`65.60/100` (`+19.8%` regret↓, `95.8%` ±1 bin) | $R^2 = 0.565$ · MAE `6.54`<br/>`65.01/100` (`+11.4%` regret↓, `84.7%` ±1 bin) | $R^2 = 0.525$ · MAE `6.34`<br/>`65.31/100` (`+15.4%` regret↓, `90.3%` ±1 bin) |
| **TU-Berlin Only** (`gbr_d3`) | $R^2 = 0.370$ · MAE `6.89`<br/>`65.79/100` (`+23.2%` regret↓, `95.8%` ±1 bin) | **$R^2 = 0.648$** · MAE **`5.90`**<br/>**`66.14/100`** (`+29.4%` regret↓, `93.1%` ±1 bin) | $R^2 = 0.528$ · MAE `6.39`<br/>`65.97/100` (`+26.5%` regret↓, `94.4%` ±1 bin) |
| **Combined** (`gbr_d4`, `175 KB`) | **$R^2 = 0.473$** · MAE `6.23`<br/>`65.76/100` (`+22.7%` regret↓, **`97.2%`** ±1 bin) | $R^2 = 0.632$ · MAE `5.97`<br/>`65.38/100` (`+17.1%` regret↓, `91.7%` ±1 bin) | **$R^2 = 0.564$** · MAE **`6.10`**<br/>`65.57/100` (`+19.8%` regret↓, **`94.4%`** ±1 bin) |

<sub>Baseline fixed $K=75$ scores `64.47/100` (Quick, Draw! Test), `64.31/100` (TU-Berlin Test), and `64.39/100` (Combined Test). On direct weighted $\log K$ regression, Combined training also yields a <b>+8 to +12 pt $R^2$ gain</b> (`0.396` vs. `0.276` QD / `0.312` TU-Berlin).</sub>

<p align="center">
  <img src="docs/assets/quickdraw_k_sweep_demo.png" width="88%" alt="Quick, Draw! Bicycle 5-Variant Fourier K-Sweep Contact Sheet" />
</p>

<p align="center">
  <img src="docs/assets/cross_domain_k_benchmark.png" width="96%" alt="Cross-Domain K-Regression Benchmark: Google Quick, Draw! vs TU-Berlin (60/20/20 Train/Val/Test)" />
</p>

---

### 3. Dual-Shoulder 5-Bar Linkage & Ultrasonic-Encoder Sensor Fusion (`path_simulation/`)
- **Physical 5-Bar Geometry**: Two stationary Feetech STS3215 servos mounted at $S_L = (-50, 0)\text{ mm}$ and $S_R = (+50, 0)\text{ mm}$ ($2d = 100\text{ mm}$, $L_1 = L_2 = 180\text{ mm}$) with coplanar upper arms and F685ZZ bearing passive elbows.
- **Singularity-Free A4 Workspace Analysis**: Identifies the Type-II parallel singularity at $y \approx 124.5\text{ mm}$ and positions the A4 physical stops at $y_{\text{offset}} = 115\text{ mm}$ with a $20\text{ mm}$ border ($y \in [135, 305]\text{ mm}$), achieving loop-closure FK error $< 2 \times 10^{-13}\text{ mm}$ and transmission angles strictly inside $[55.9^\circ, 173.5^\circ]$.
- **Position-Commanded STS3215 Plant & 6-State Bias-Observing Multi-Rate KF**: Models the hardware UART workflow—commanding 12-bit STS3215 target ticks directly from `p_cmd` with physical spline zeroing offset, link machining tolerance, nib compliance flex, gear backlash, and servo settling—fusing **100 Hz STS3215 magnetic encoder FK** with **40 Hz HC-SR04 ultrasonic ToF trilateration** ($\text{RX}_{L/R}$ at $\pm 100\text{ mm}$, DS18B20 temperature-compensated $c(T) = 331.3 + 0.606 T$) + Mahalanobis outlier gating on `frieren_path.npy`:

| Estimation / Control Mode | Tracking RMSE (`frieren_path.npy`) | Relative Improvement |
| :--- | :---: | :---: |
| **Open-Loop IK** (uncalibrated spline/link tolerances) | `5.48 mm` | Baseline |
| **Encoder-Only FK** (100 Hz STS3215 feedback) | `5.36 mm` | `-2.2%` |
| **6-State Bias-Observing KF + 40 Hz Ultrasonic ToF + PID** | **`2.07 mm`** | **`-62.2%`** |

- Complete mechanical, BOM, wiring, and bring-up spec: [**`docs/hardware_architecture.md`**](docs/hardware_architecture.md).

<p align="center">
  <img src="docs/assets/five_bar_snapshot.png" width="46%" alt="Dual-Shoulder 5-Bar Robot Linkage & Ultrasonic ToF Rays" />
  <img src="docs/assets/sensor_fusion_benchmark.png" width="52%" alt="6-State Multi-Rate Kalman Filter + PID Sensor Fusion Benchmark" />
</p>

---

## Repository Layout

<details>
<summary><strong>Expand full repository layout</strong></summary>

```text
autonomous-image-generation-and-drawing/
├── docs/
│   ├── continuous_line_drawing_report.pdf   # Full 20-page MDM2 research report
│   ├── hardware_architecture.md             # Dual-shoulder 5-bar BOM, wiring & bring-up spec
│   └── assets/                              # Showcase figures, GIF & MP4 embedded in README
├── path_generation/                         # Core 5-step one-line vectorisation, Canny & Fourier package
│   ├── graph_formulation.py                 # Step 1: Binarisation / Canny, Lee thinning, Rutovitz CN, RDP
│   ├── double_mst.py                        # Step 2: Corner/edge split & Double MST bridging
│   ├── route_mapping.py                     # Step 3: Chinese Postman & min-angle Fleury tour
│   ├── fourier_reconstruction.py            # Step 4: Uniform N=10k resample, DFT & K-sweep helpers
│   ├── metrics.py                           # Step 5: Normalised Hausdorff accuracy & smoothness
│   ├── full_pipeline.py                     # End-to-end Steps 1-5 driver & CLI
│   └── formulation_main.py                  # Standalone Steps 1-3 driver & CLI
├── k_selection/                             # Quick, Draw! & TU-Berlin datasets, Gemini judge & K-regression
│   ├── quickdraw_loader.py                  # 60-category complexity-stratified Quick, Draw! fetcher
│   ├── tuberlin_loader.py                   # 60-category complexity-stratified TU-Berlin loader (HF Parquet)
│   ├── feature_extractor.py                 # 43 scale-invariant pre-Fourier features
│   ├── dataset_builder.py                   # Resumable 5-variant K-sweep + contact sheets + manifest.json
│   ├── gemini_judge.py                      # Multi-model Gemini 1-100 judge with .env & parallel-models
│   ├── train_k_regressor.py                 # GroupKFold score-surface & direct best-K training
│   └── benchmark_datasets.py                # Strict 60/20/20 Train/Val/Test cross-domain 3x3 benchmark
├── path_simulation/                         # Dual-shoulder 5-bar robotics & ROS 2 simulation
│   ├── ik_solver.py                         # 5-bar elbow-outward IK, shoulder-only FK & STS3215 ticks
│   ├── ultrasonic.py                        # DS18B20 speed-of-sound & HC-SR04 ToF trilateration
│   ├── trajectory_sim.py                    # 6-state multi-rate KF + PID & sensor-fusion benchmark
│   ├── visualizer.py                        # Pure-Python 5-bar snapshot PNG & animated GIF
│   ├── robot_arm.urdf                       # Dual-shoulder 5-bar URDF with A4 sheet & RX mounts
│   ├── arm_publisher.py                     # ROS 2 /joint_states, /pen_trail & /ultrasonic_rays node
│   ├── rviz/drawing_robot.rviz              # Preconfigured RViz2 layout (RobotModel + markers + camera)
│   └── launch/display_robot.launch.py       # Single-command ROS 2 Jazzy + RViz2 launch file
├── scripts/
│   └── run_end_to_end.py                    # Unified CLI: Sketch/Photo -> One-Line -> 5-Bar IK -> Sim -> GIF
├── data/
│   ├── sample_paths/                        # frieren_path.npy, example_path.npy
│   ├── demo_k_sweep/                        # Curated 3-sketch demo of K-sweep outputs & CSV schema
│   └── k_selection_model/                   # 720-sketch QD+TU-Berlin CSVs, benchmark JSON & trained models
├── tests/                                   # Automated pytest suite (11 unit & integration tests)
├── pyproject.toml
└── requirements.txt
```

</details>

---

## Quickstart

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: only required for --use-canny photo/logo mode
pip install opencv-python
```

### 2. Run the Full Test Suite
```bash
pytest -v
```

### 3. Unified End-to-End Run (Sketch / Photo → One-Line → 5-Bar IK → Ultrasonic KF+PID → GIF)
```bash
# From a live Google Quick, Draw! sketch using the pretrained combined (QD + TU-Berlin) K-selector
python3 scripts/run_end_to_end.py \
  --quickdraw-category hedgehog --index 0 \
  --k-model data/k_selection_model/k_selector_combined.joblib \
  --output-dir outputs/e2e_hedgehog

# From a shaded photo or logo using bilateral + auto-Canny edge detection
python3 scripts/run_end_to_end.py \
  --input-image path/to/photo_or_logo.png --use-canny \
  --k-model data/k_selection_model/k_selector_combined.joblib \
  --output-dir outputs/e2e_canny

# Or from an existing .npy trajectory
python3 scripts/run_end_to_end.py \
  --input-npy data/sample_paths/frieren_path.npy \
  --output-dir outputs/e2e_frieren
```

### 4. Build Multi-Domain Datasets (Quick, Draw! + TU-Berlin), Judge via Gemini & Run Cross-Domain Benchmark
```bash
# Step A1: Build 360-sketch Quick, Draw! dataset (1,800 K-variants)
python3 -m k_selection.dataset_builder \
  --source quickdraw --per-category 6 --workers 2 \
  --output-dir outputs/quickdraw_dataset

# Step A2: Build 360-sketch TU-Berlin dataset (1,800 K-variants)
python3 -m k_selection.dataset_builder \
  --source tuberlin --per-category 6 --workers 2 \
  --output-dir outputs/tuberlin_dataset

# Step B: Score all 5 randomized A-E variants per sketch on a 1-100 scale
# (reads GEMINI_API_KEY from environment or gitignored .env; --parallel-models enforces 4 RPM per model)
python3 -m k_selection.gemini_judge \
  --manifest outputs/tuberlin_dataset/manifest.json \
  --models gemini-3.8-flash gemini-3.7-flash gemini-3.6-flash gemini-3.5-flash \
  --rpm 4 --parallel-models

# Step C: Run strict 60/20/20 Train/Val/Test separated & combined cross-domain benchmark
python3 -m k_selection.benchmark_datasets \
  --quickdraw-dir outputs/quickdraw_dataset \
  --tuberlin-dir outputs/tuberlin_dataset \
  --output-dir data/k_selection_model \
  --figure-path docs/assets/cross_domain_k_benchmark.png
```

---

## Interactive 3D RViz2 Visualization (ROS 2 Jazzy — WSL2 or Docker)

> See the live simulation GIF at the top of this README or watch the full 1200×900 30 fps recording: [`docs/assets/rviz2_full_simulation.mp4`](docs/assets/rviz2_full_simulation.mp4).

### Option A: Native WSL2 (Ubuntu 24.04 + WSLg) with ROS 2 Jazzy
1. Source ROS 2 Jazzy:
   ```bash
   source /opt/ros/jazzy/setup.bash
   ```
2. Generate a dual-shoulder joint trajectory (`outputs/trajectory_angles.npy`):
   ```bash
   python3 -m path_simulation.ik_solver data/sample_paths/frieren_path.npy -o outputs/trajectory_angles.npy
   ```
3. Launch `robot_state_publisher`, `arm_publisher.py`, and preconfigured `rviz2` (`path_simulation/rviz/drawing_robot.rviz` automatically loads `base_link`, `RobotModel`, `/pen_trail`, `/ultrasonic_rays`, and the aimed camera):
   ```bash
   ros2 launch path_simulation/launch/display_robot.launch.py \
     trajectory_path:=outputs/trajectory_angles.npy
   ```

<details>
<summary><strong>Option B: Docker (<code>osrf/ros:jazzy-desktop</code>)</strong></summary>

```bash
xhost +local:docker
docker run --rm --net=host \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$(pwd)":/workspace -w /workspace \
  osrf/ros:jazzy-desktop \
  bash -c "source /opt/ros/jazzy/setup.bash && ros2 launch path_simulation/launch/display_robot.launch.py trajectory_path:=/workspace/outputs/trajectory_angles.npy"
```

</details>

---

## References & Documentation
- **Research Report**: [Continuous Line Drawing via Graph Routing, Fourier Descriptors, and Aesthetic Optimisation (PDF)](docs/continuous_line_drawing_report.pdf)
- **Hardware Spec**: [Dual-Shoulder 5-Bar Mechanical, Ultrasonic & Electronics Architecture](docs/hardware_architecture.md)
- **Benchmark Data**: [Strict 60/20/20 Cross-Domain Benchmark Results (JSON)](data/k_selection_model/cross_domain_benchmark.json)
- **License**: [MIT License](LICENSE)
