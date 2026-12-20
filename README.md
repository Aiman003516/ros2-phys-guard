# ros2-phys-guard (`PhysGuard`)

Deterministic **physical-semantics, coordinate-frame, quaternion, and SI-unit PR verification gate** for ROS 2 (`Python` & `C++`) and URDF/Xacro robotics codebases.

> Standard compilers and linters (`clang-tidy`, `cppcheck`, `ament_lint`) check syntax — **they cannot tell when you pass `[x, y, z, w]` into a `[w, x, y, z]` API, mix `deg` into `math.sin()`, or typo a `tf2` URDF frame name.** `PhysGuard` catches silent physical-logic regressions deterministically before simulation or hardware crashes.

## Implemented Checks (v0.2.1)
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

## License & DatumLatch Ecosystem
- **Open-Source Core (`Apache-2.0`):** Both `ros2-phys-guard` (`physguard` CLI) and [DatumLatch](https://github.com/Aiman003516/datumlatch) (`datumlatch` CLI, [datumlatch.dev](https://datumlatch.dev)) are licensed under **Apache License 2.0** ([LICENSE](LICENSE)).
- **Companion Cross-File Verifier (`DatumLatch`):** Multi-node `Launch/YAML/ros2_control/DDS QoS`, Humble→Jazzy/Lyrical migration drift (`PRO-MIG001`), SARIF 2.1.0 with `datumlatch-ignore`, and workspace SPDX 2.3 SBOM generation run cleanly offline in `Aiman003516/datumlatch`.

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
