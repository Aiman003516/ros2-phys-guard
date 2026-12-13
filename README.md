# ros2-phys-guard (`PhysGuard`)

Deterministic **physical-semantics, coordinate-frame, quaternion, and SI-unit PR verification gate** for ROS 2 (`Python` & `C++`) and URDF/Xacro robotics codebases.

> Standard compilers and linters (`clang-tidy`, `cppcheck`, `ament_lint`) check syntax — **they cannot tell when you pass `[x, y, z, w]` into a `[w, x, y, z]` API, mix `deg` into `math.sin()`, or typo a `tf2` URDF frame name.** `PhysGuard` catches silent physical-logic regressions deterministically before simulation or hardware crashes.

## Implemented Checks (v0.2.0)
| Rule ID (Py / C++) | Category | What It Catches |
|---|---|---|
| `PG001` / `CPG001` | Quaternion Order | Mixing `[x, y, z, w]` (`geometry_msgs`, `scipy`, `tf2`) with `[w, x, y, z]` (`transforms3d`, `pyquaternion`, `mujoco`, `Eigen::Quaternion` ctor) |
| `PG002` / `CPG002` | Quaternion Norm | Zero/unnormalized quaternion literals or partial `.orientation.x/y/z` writes without setting `.w` / calling `.normalize()` |
| `PG003` / `CPG003` | Coordinate Frames | Typos/missing `frame_id` or `child_frame_id` strings not present in repo `.urdf`/`.xacro` links (with close-match suggestions), plus self-transforms (`lookup_transform("A", "A")`) |
| `PG004` / `CPG004` | Physical Units (REP-103) | Degree variables (`*_deg`/`*_degrees`) passed directly to radian trig/euler/angular-velocity APIs; `*_mm`/`*_cm` assigned directly to meter fields; `radians(*_rad)` double conversion; mixed-unit arithmetic |
| `PG005` / `CPG005` | Numerical Rotation Safety | Unclamped `asin`/`arcsin`/`acos`/`arccos` inside quaternion-to-Euler math (prevents `NaN`/`ValueError` under floating-point drift at `±1.0`) |
| `UG001` / `PG006` / `CPG006` | URDF Kinematic Graph | Disconnected orphan links in URDF/Xacro and `lookup_transform` calls crossing disconnected joint subtrees |
| `PG007` | Z3 SMT Control Prover | Path-sensitive Z3 mathematical proof catching reachable division by zero (`dt == 0`, `norm == 0`) with concrete counterexamples |
| `YPG003` / `YPG004` | YAML Config Sanity | Missing URDF frame names in ROS 2 parameter YAMLs, plus degree-sized numbers (`|val| > 2*pi`) stored in `*_rad` keys |

## License & Commercial Core
- **This public wedge (`ros2-phys-guard`):** Licensed under **Apache License 2.0** (`LICENSE`) — free and open-source for internal robotics CI/CD, research, and commercial robotics workflows.
- **Enterprise & Pre-Release Compliance (`physguard-pro`):** Multi-node `Launch/YAML/ros2_control/DDS QoS` contracts, signed **EU Machinery Regulation (EU) 2023/1230 / ISO 10218:2025 / ISO 3691-4:2023 / EU CRA** pre-release evidence bundles, and air-gapped Docker appliances are offered commercially.

## Quick Usage
```bash
# Run deterministic scan with Rich terminal table (exits 1 on critical/high findings)
python -m ros2_phys_guard examples/demo_robot_pkg

# Output GitHub Pull Request review comment Markdown
python -m ros2_phys_guard examples/demo_robot_pkg --format markdown

# Hybrid Mode: Optional Gemini contextual review + GitHub patch suggestion blocks
# (Sends ONLY localized +/- 12-line snippets around findings, never full repos)
set GEMINI_API_KEY=your_key
python -m ros2_phys_guard examples/demo_robot_pkg --format markdown --with-ai
```

## Use as a GitHub Action
```yaml
- uses: Aiman003516/ros2-phys-guard@main
  with:
    target_path: "."
    with_ai: "false" # Set "true" with secrets.GEMINI_API_KEY for PR fix suggestions
```

## Run Tests
```bash
pytest -v
```

## Day-2 Real-World Validation Plan
1. Clone 3–5 active open-source ROS 2 repositories (`nav2`, `turtlebot3`, `px4_ros_com`, or community mobile-manipulator packages).
2. Run `python -m ros2_phys_guard <repo> --format json` to measure false positives vs genuine catches.
3. Add **Hybrid Phase 2 (`Gemini` Contextual Disambiguator)** only for ambiguous findings (`low-confidence` cases) + PR auto-diff generation — preserving deterministic guarantees (`Neuro-Symbolic Gate`).
