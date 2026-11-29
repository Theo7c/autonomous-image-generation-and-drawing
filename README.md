# Autonomous One-Line Drawing Generation & Dual-Shoulder 5-Bar Drawing Robot

<p align="center">
  <img src="docs/assets/rviz2_full_simulation.gif" width="84%" alt="Live ROS 2 Jazzy + RViz2 Dual-Shoulder 5-Bar Drawing Simulation" />
</p>
<p align="center">
  <em>Live ROS 2 Jazzy + RViz2 3D simulation of the Dual-Shoulder 5-Bar robot tracing a Fourier-smoothed one-line portrait with real-time ultrasonic ToF localization rays (<a href="docs/assets/rviz2_full_simulation.mp4">full 1200×900 30 fps MP4</a>).</em>
</p>

An end-to-end computational geometry, machine learning, and robotics pipeline that converts arbitrary sketches into smooth, unbroken single-line trajectories and executes them on a **2-DOF Dual-Shoulder 5-Bar Planar Parallel Drawing Robot** localized by **100 Hz magnetic encoder forward kinematics + 40 Hz ultrasonic Time-of-Flight (ToF) trilateration**.

> **Research Report (PDF):** Built upon university research — [**Continuous Line Drawing via Graph Routing, Fourier Descriptors, and Aesthetic Optimisation (`docs/continuous_line_drawing_report.pdf`)**](docs/continuous_line_drawing_report.pdf) — and extended with dual-domain **Quick, Draw! + TU-Berlin** dataset generation (`720` sketches / `3,600` $K$-variants), **Gemini 1–100 multimodal aesthetic judging**, strict 60/20/20 cross-domain ML $K$-selection, and full closed-loop 5-bar robotics simulation & ROS 2 / RViz2 integration.
>
> **Key Documentation:** [Research Paper (PDF)](docs/continuous_line_drawing_report.pdf) · [5-Bar Hardware & Ultrasonic Spec](docs/hardware_architecture.md) · [Cross-Domain ML Benchmark (JSON)](data/k_selection_model/cross_domain_benchmark.json)

---

## System Architecture

```mermaid
flowchart LR
    subgraph In["1. Sketch Input"]
        A1["Local Raster Sketch\n(PNG / JPG)"]
        A2["Google Quick, Draw!\n(Streaming NDJSON)"]
    end

    subgraph Gen["2. One-Line Generation (path_generation/)"]
        B1["Step 1: Binarise, Lee Thinning,\nRutovitz CN, RDP & Prune"]
        B2["Step 2: Sharp-Corner Split &\nDouble MST Bridging"]
        B3["Step 3: Chinese Postman &\nMin-Angle Fleury Euler Tour"]
        B4["Step 4-5: Uniform Resample (N=10k),\nDFT Truncation (K) & Metrics"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph ML["3. ML K-Selection (k_selection/)"]
        C1["Pre-Fourier Feature Extraction\n(43 topological, geometric\n& spectral descriptors)"]
        C2["5-Variant K-Sweep\n(K = 15, 35, 75, 150, 300\n+ Percentile Anchors)"]
        C3["Gemini Free-Tier Judge\n(Randomized A-E,\n1-100 Quality Scores)"]
        C4["Regression Model\n(Score Surface f(X,K)->1..100\n& Direct Best-K)"]
        C1 --> C3
        C2 --> C3 --> C4
    end

    subgraph Rob["4. 5-Bar Robot & Sensor Fusion (path_simulation/)"]
        D1["Singularity-Free A4 Mapping\n& Dual-Shoulder 5-Bar IK/FK"]
        D2["6-State Bias-Observing KF + PID\n100 Hz STS3215 Encoder FK +\n40 Hz HC-SR04 Ultrasonic ToF"]
        D3["Pure-Python Animator (GIF/PNG)\n& ROS 2 Jazzy + RViz2 Launch"]
        D1 --> D2 --> D3
    end

    A1 --> B1
    A2 --> B1
    B3 --> C1
    B3 --> C2
    B4 --> D1
    C4 -.->|Predicted K*| B4
```

---

## Key Technical Highlights

### 1. Graph-Theoretic & Fourier One-Line Generation (`path_generation/`)
- **Medial-Axis Vectorisation**: Scale-invariant binarisation, Lee's topology-preserving thinning, Rutovitz crossing-number ($X(p)$) junction/endpoint clustering, Ramer–Douglas–Peucker decimation ($\varepsilon = 0.001 D$), close-junction contraction, and whisker pruning.
- **Parity-Aware Double MST Bridging**: Sharp-corner ($\ge 65^\circ$) and long-edge ($L_{\max} = 0.05 D$) subdivision followed by two-pass Kruskal MST with dynamic degree-parity and crossing penalties, plus exact T-join parity and cycle pruning.
- **Continuous Routing & DFT Smoothing**: Chinese Postman minimum-weight matching (Edmonds' blossom algorithm) + modified minimum-deflection Fleury Eulerian circuit, uniformly resampled ($N = 10{,}000$) into complex coordinates $z_n = x_n + i y_n$ and smoothed via symmetric low-pass DFT truncation.
- **Quantitative Evaluation**: $O(N \log N)$ `cKDTree` normalised two-way Hausdorff accuracy ($d_{\text{norm}} \in [0, 1]$) and discrete interior turning-angle smoothness ($S \in [0, 1]$).
- Full mathematical formulation & 42-participant survey evaluation: [**`docs/continuous_line_drawing_report.pdf`**](docs/continuous_line_drawing_report.pdf).

### 2. Multi-Domain Sketch Dataset (Quick, Draw! & TU-Berlin), Gemini 1–100 VLM Judging & $K$-Regression (`k_selection/`)
- **Dual-Domain Sketch Ingestion**: Streams recognized 20-second doodles from **Google Quick, Draw!** (`60` categories × `6` strata = `360` sketches) and detailed untimed human sketches from **TU-Berlin** (`60` categories × `6` strata = `360` sketches via `tuberlin_loader.py`) — **720 total sketches (`3,600` $K$-variants)**.
- **43 Pre-Fourier Features**: Extracts scale-invariant raster, base-graph ($C, |V|, |E|$, cyclomatic number, endpoints, junctions), subdivision/bridging (sharp-corner density, bridge ratio), Eulerian routing (tortuosity $L/D$, CPP doubling overhead, RMS/acute turning angles), and pre-truncation Parseval spectral energy features ($K_{90}, K_{95}, K_{99}$, spectral centroid & entropy).
- **Anti-Bias Gemini Judge (`k_selection/gemini_judge.py`)**: Evaluates 5 Fourier reconstructions alongside the original sketch in a single multimodal API call, cycling across calibrated Flash models (`gemini-3.8-flash` through `gemini-3.5-flash`, `±1.1 pt` cross-model agreement), shuffling candidates into neutral slots `Option A–E`, enforcing strict JSON `1–100` scoring, `.env` loading, per-model RPM pacing (`4 RPM/model`), and incremental JSONL checkpoint resume.
- **Strict 60/20/20 Train / Validation / Held-Out Test Cross-Domain Benchmark (`k_selection/benchmark_datasets.py`)**: Splits each domain strictly by `sketch_id` (stratified by `best_k`) into **60% Train / 20% Validation (model selection only) / 20% Untouched Held-Out Test**, evaluating **Quick, Draw!-Only**, **TU-Berlin-Only**, and **Combined** models across all 3 held-out test sets:
  - **TU-Berlin Only (`gbr_d3`)**: **`Test R² = 0.648`** (`MAE = 5.90`) on TU-Berlin Test (**`66.14 / 100`** vs `64.31` fixed `K=75`, **`+29.4%` regret reduction**), and strong zero-shot transfer to Quick, Draw! Test (`65.79 / 100`, `+23.2%` regret reduction).
  - **Quick, Draw! Only (`extratrees_leaf2`)**: **`Test R² = 0.470`** (`MAE = 6.14`) on Quick, Draw! Test (`65.60 / 100`, `+19.8%` regret reduction, `95.8%` within `±1` $K$-bin).
  - **Combined (`gbr_d4`, `175 KB`)**: Highest overall **`Combined Test R² = 0.564`** (`MAE = 6.10`, `94.4%` within `±1` $K$-bin), highest Quick, Draw! Test `R² = 0.473` (`97.2%` within `±1` $K$-bin), and **`0.632` $R^2$** on TU-Berlin Test — plus **`+8` to `+12` pt $R^2$ gain** on direct $\log K$ regression (`0.396` vs `0.276` QD / `0.312` TU-Berlin).

<p align="center">
  <img src="docs/assets/quickdraw_k_sweep_demo.png" width="88%" alt="Quick, Draw! Bicycle 5-Variant Fourier K-Sweep Contact Sheet" />
</p>

<p align="center">
  <img src="docs/assets/cross_domain_k_benchmark.png" width="96%" alt="Cross-Domain K-Regression Benchmark: Google Quick, Draw! vs TU-Berlin (60/20/20 Train/Val/Test)" />
</p>

### 3. Dual-Shoulder 5-Bar Linkage & Ultrasonic-Encoder Sensor Fusion (`path_simulation/`)
- **Physical 5-Bar Geometry**: Two stationary Feetech STS3215 servos mounted at $S_L = (-50, 0)\text{ mm}$ and $S_R = (+50, 0)\text{ mm}$ ($2d = 100\text{ mm}$, $L_1 = L_2 = 180\text{ mm}$) with coplanar upper arms and F685ZZ bearing passive elbows.
- **Singularity-Free A4 Workspace Analysis**: Identifies the Type-II parallel singularity at $y \approx 124.5\text{ mm}$ and positions the A4 physical stops at $y_{\text{offset}} = 115\text{ mm}$ with a $20\text{ mm}$ border ($y \in [135, 305]\text{ mm}$), achieving loop-closure FK error $< 2 \times 10^{-13}\text{ mm}$ and transmission angles strictly inside $[55.9^\circ, 173.5^\circ]$.
- **Position-Commanded STS3215 Plant & 6-State Bias-Observing Multi-Rate KF**: Models the actual hardware UART workflow—commanding 12-bit STS3215 target ticks directly from `p_cmd` (no artificial unbounded random walk) with physical spline zeroing offset, link machining tolerance, nib compliance flex, gear backlash, and servo settling—then fuses **100 Hz STS3215 magnetic encoder FK** with **40 Hz HC-SR04 ultrasonic ToF trilateration** ($\text{RX}_{L/R}$ at $\pm 100\text{ mm}$, DS18B20 temperature-compensated $c(T) = 331.3 + 0.606 T$) + Mahalanobis outlier gating, reducing tracking RMSE from **5.48 mm (open-loop IK)** and **5.36 mm (encoder-only)** down to **2.07 mm** (`62.2%` reduction) on `frieren_path.npy`.
- Complete mechanical, wiring, and bring-up spec: [**`docs/hardware_architecture.md`**](docs/hardware_architecture.md).

<p align="center">
  <img src="docs/assets/five_bar_snapshot.png" width="46%" alt="Dual-Shoulder 5-Bar Robot Linkage & Ultrasonic ToF Rays" />
  <img src="docs/assets/sensor_fusion_benchmark.png" width="52%" alt="6-State Multi-Rate Kalman Filter + PID Sensor Fusion Benchmark" />
</p>

---

## Repository Layout

```text
autonomous-image-generation-and-drawing/
├── docs/
│   ├── continuous_line_drawing_report.pdf   # Full 20-page MDM2 research report
│   ├── hardware_architecture.md             # Dual-shoulder 5-bar BOM, wiring & bring-up spec
│   └── assets/                              # Showcase figures embedded in README
├── path_generation/                         # Core 5-step one-line vectorisation & Fourier package
│   ├── graph_formulation.py                 # Step 1: Binarisation, Lee thinning, Rutovitz CN, RDP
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
│   └── run_end_to_end.py                    # Unified CLI: Sketch -> One-Line -> 5-Bar IK -> Sim -> GIF
├── data/
│   ├── sample_paths/                        # frieren_path.npy, example_path.npy
│   ├── demo_k_sweep/                        # Curated 3-sketch demo of K-sweep outputs & CSV schema
│   └── k_selection_model/                   # 720-sketch QD+TU-Berlin CSVs, benchmark JSON & trained models
├── tests/                                   # Automated pytest suite (10 unit & integration tests)
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full Test Suite
```bash
pytest -v
```

### 3. Unified End-to-End Run (Sketch → One-Line → 5-Bar IK → Ultrasonic KF+PID → GIF)
```bash
# From a live Google Quick, Draw! sketch using the pretrained combined (QD + TU-Berlin) K-selector
python3 scripts/run_end_to_end.py \
  --quickdraw-category hedgehog --index 0 \
  --k-model data/k_selection_model/k_selector_combined.joblib \
  --output-dir outputs/e2e_hedgehog

# Or from a local PNG sketch (or existing .npy trajectory)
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

### Option B: Docker (`osrf/ros:jazzy-desktop`)
```bash
xhost +local:docker
docker run --rm --net=host \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$(pwd)":/workspace -w /workspace \
  osrf/ros:jazzy-desktop \
  bash -c "source /opt/ros/jazzy/setup.bash && ros2 launch path_simulation/launch/display_robot.launch.py trajectory_path:=/workspace/outputs/trajectory_angles.npy"
```

---

## References & Documentation
- **Research Report**: [Continuous Line Drawing via Graph Routing, Fourier Descriptors, and Aesthetic Optimisation (PDF)](docs/continuous_line_drawing_report.pdf)
- **Hardware Spec**: [Dual-Shoulder 5-Bar Mechanical, Ultrasonic & Electronics Architecture](docs/hardware_architecture.md)
- **License**: [MIT License](LICENSE)
