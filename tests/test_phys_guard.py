"""Tests for URDF parsing, Python AST checker, C++ checker, and CLI gate."""

from __future__ import annotations

from pathlib import Path
from typer.testing import CliRunner

from ros2_phys_guard.cli import app
from ros2_phys_guard.scanner import scan_path


def _write(tmp: Path, rel: str, content: str) -> Path:
    p = tmp / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def test_python_quaternion_wxyz_vs_xyzw_mix(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "node.py",
        """
import transforms3d.quaternions as tq
from scipy.spatial.transform import Rotation
from geometry_msgs.msg import Quaternion

def bad_conversions(msg: Quaternion, q_wxyz):
    w, x, y, z = 1.0, 0.0, 0.0, 0.0
    m = tq.quat2mat([msg.x, msg.y, msg.z, msg.w])
    r = Rotation.from_quat([w, x, y, z])
    q = Quaternion(0.0, 0.0, 0.0, 0.0)
    return m, r, q
""",
    )
    report = scan_path(tmp_path)
    rules = [f.rule_id for f in report.findings]
    assert "PG001" in rules
    assert "PG002" in rules
    assert sum(1 for r in rules if r == "PG001") >= 2


def test_python_partial_orientation_write_and_clean_norm(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pose_pub.py",
        """
def broken_pose(msg):
    msg.pose.orientation.x = 0.5
    msg.pose.orientation.y = 0.5
    msg.pose.orientation.z = 0.0

def valid_pose(msg):
    msg.pose.orientation.x = 0.0
    msg.pose.orientation.y = 0.0
    msg.pose.orientation.z = 0.0
    msg.pose.orientation.w = 1.0
""",
    )
    report = scan_path(tmp_path)
    assert len(report.findings) == 1
    assert report.findings[0].rule_id == "PG002"
    assert report.findings[0].line == 3


def test_urdf_frame_typo_and_self_transform(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "urdf/robot.urdf.xacro",
        """
<robot name="bot">
  <link name="base_link"/>
  <link name="camera_link_optical"/>
  <joint name="cam_joint" type="fixed">
    <parent link="base_link"/>
    <child link="camera_link_optical"/>
  </joint>
</robot>
""",
    )
    _write(
        tmp_path,
        "tf_node.py",
        """
def publish_tf(tf_buf, msg):
    msg.header.frame_id = "camera_optical"  # typo vs camera_link_optical
    t = tf_buf.lookup_transform("base_link", "base_link")
    ok = tf_buf.lookup_transform("base_link", "camera_link_optical")
    return t, ok
""",
    )
    report = scan_path(tmp_path)
    msgs = [f.message for f in report.findings]
    assert len(report.findings) == 2
    assert any("camera_link_optical" in m for m in msgs)
    assert any("identical frames" in m for m in msgs)


def test_physical_units_deg_rad_mm_and_clean_conversion(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "control.py",
        """
import math
from scipy.spatial.transform import Rotation

def buggy(yaw_deg, offset_mm, roll_rad, pose, twist):
    a = math.sin(yaw_deg)
    b = math.radians(roll_rad)
    pose.position.x = offset_mm
    twist.angular.z = yaw_deg
    total = yaw_deg + roll_rad
    return a, b, total

def clean(yaw_deg, offset_mm, pose, twist):
    a = math.sin(math.radians(yaw_deg))
    r = Rotation.from_euler("z", yaw_deg, degrees=True)
    pose.position.x = offset_mm * 0.001
    twist.angular.z = math.radians(yaw_deg)
    return a, r
""",
    )
    report = scan_path(tmp_path)
    # Only the 5 bugs in buggy() should trigger; clean() must emit zero findings
    assert len(report.findings) == 5
    assert all(f.line <= 11 for f in report.findings)


def test_cpp_eigen_vs_tf2_and_units(tmp_path: Path) -> None:
    _write(tmp_path, "robot.urdf", '<robot name="r"><link name="base_link"/><link name="lidar_link"/></robot>')
    _write(
        tmp_path,
        "src/imu_node.cpp",
        """
#include <cmath>
#include <Eigen/Geometry>
#include <tf2/LinearMath/Quaternion.h>

void broken(double yaw_deg, double x, double y, double z, double w) {
    // Bug 1: Eigen constructor expects (w, x, y, z)
    Eigen::Quaterniond q(x, y, z, w);
    // Bug 2: unnormalized tf2 quaternion
    tf2::Quaternion tq(1.0, 1.0, 0.0, 1.0);
    // Bug 3: deg passed directly to std::sin
    double s = std::sin(yaw_deg);
    // Clean conversion should NOT trigger
    double ok = std::cos(yaw_deg * M_PI / 180.0);
    msg.header.frame_id = "lidar_lnk";
}
""",
    )
    report = scan_path(tmp_path)
    rules = [f.rule_id for f in report.findings]
    assert "CPG001" in rules
    assert "CPG002" in rules
    assert "CPG003" in rules
    assert "CPG004" in rules
    assert len(report.findings) == 4


def test_cli_exit_code_and_markdown_output(tmp_path: Path) -> None:
    _write(tmp_path, "bad.py", "import math\nx = math.cos(yaw_deg)\n")
    runner = CliRunner()
    res = runner.invoke(app, [str(tmp_path), "--format", "markdown"])
    assert res.exit_code == 1
    assert "PhysGuard ROS 2 Physical Semantics Report" in res.stdout
    assert "PG004" in res.stdout


def test_unclamped_asin_in_quaternion_to_euler_and_clean_clip(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "euler.py",
        """
import numpy as np

def quat_to_euler_buggy(q):
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    return np.arcsin(sinp)

def quat_to_euler_safe(q):
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    sinp = np.clip(sinp, -1.0, 1.0)
    return np.arcsin(sinp)
""",
    )
    report = scan_path(tmp_path)
    assert len(report.findings) == 1
    assert report.findings[0].rule_id == "PG005"
    assert report.findings[0].line == 6


def test_cpp_unclamped_asin_and_clean_clamp(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/quat.cpp",
        """
#include <cmath>
#include <algorithm>
void bad(double qx, double qy, double qz, double qw) {
    double sinp = 2.0 * (qw * qy - qz * qx);
    double pitch = std::asin(sinp);
}
void good(double sinp_val) {
    double pitch = std::asin(std::clamp(sinp_val, -1.0, 1.0));
}
""",
    )
    report = scan_path(tmp_path)
    assert len(report.findings) == 1
    assert report.findings[0].rule_id == "CPG005"
    assert report.findings[0].line == 6


def test_yaml_frame_and_radian_sanity(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "urdf/bot.urdf",
        '<robot name="b"><link name="base_link"/><link name="lidar_link"/></robot>',
    )
    _write(
        tmp_path,
        "config/ekf.yaml",
        """
ekf_node:
  ros__parameters:
    base_link_frame: base_lnk
    max_yaw_rad: 45.0
    valid_yaw_rad: 1.57
    grab_frame_rate: 30
""",
    )
    report = scan_path(tmp_path)
    rules = [f.rule_id for f in report.findings]
    assert "YPG003" in rules
    assert "YPG004" in rules
    assert len(report.findings) == 2


def test_hybrid_ai_reviewer_preserves_critical_and_formats_suggestion(tmp_path: Path) -> None:
    from ros2_phys_guard.ai_reviewer import review_findings_with_ai
    from ros2_phys_guard.cli import format_markdown_report

    _write(tmp_path, "ctrl.py", "import math\nx = math.sin(yaw_deg)\n")
    report = scan_path(tmp_path)
    assert len(report.findings) == 1

    # Mock LLM claiming false positive -> CRITICAL deterministic gate must STILL stay confirmed!
    def mock_caller(model: str, prompt: str) -> str:
        return (
            '```json\n'
            '{"is_true_positive": false, "explanation": "Convert degrees to radians.", '
            '"fixed_code": "x = math.sin(math.radians(yaw_deg))"}\n'
            '```'
        )

    reviews = review_findings_with_ai(report, caller=mock_caller)
    assert 0 in reviews
    assert reviews[0].is_true_positive is True
    md = format_markdown_report(report, reviews)
    assert "```suggestion" in md
    assert "math.radians(yaw_deg)" in md


def test_urdf_kinematic_island_and_disconnected_lookup(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "urdf/robot.urdf",
        """
<robot name="split_bot">
  <link name="base_link"/>
  <link name="wheel_link"/>
  <link name="orphan_cam_link"/>
  <joint name="wheel_j" type="continuous">
    <parent link="base_link"/>
    <child link="wheel_link"/>
  </joint>
</robot>
""",
    )
    _write(
        tmp_path,
        "node.py",
        """
def read_tf(tf_buf):
    ok = tf_buf.lookup_transform("base_link", "wheel_link")
    broken = tf_buf.lookup_transform("base_link", "orphan_cam_link")
    return ok, broken
""",
    )
    _write(
        tmp_path,
        "src/node.cpp",
        """
void read_tf_cpp() {
    auto tf = buf.lookupTransform("base_link", "orphan_cam_link");
}
""",
    )
    report = scan_path(tmp_path)
    rules = [f.rule_id for f in report.findings]
    assert "UG001" in rules
    assert "PG006" in rules
    assert "CPG006" in rules
    assert len(report.findings) == 3


def test_z3_smt_proves_dt_division_and_safe_guards(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "pid.py",
        """
def pid_buggy(err, prev_err, now, last_t, kd):
    dt = now - last_t
    d_err = (err - prev_err) / dt
    return kd * d_err

def pid_guarded_early_return(err, prev_err, now, last_t, kd):
    dt = now - last_t
    if dt <= 0.0:
        return 0.0
    d_err = (err - prev_err) / dt
    return kd * d_err

def pid_guarded_max(err, prev_err, now, last_t, kd):
    dt = max(now - last_t, 1e-6)
    return kd * (err - prev_err) / dt

def pid_guarded_ternary(err, prev_err, dt):
    return (err - prev_err) / dt if dt > 0.0 else 0.0
""",
    )
    report = scan_path(tmp_path)
    assert len(report.findings) == 1
    assert report.findings[0].rule_id == "PG007"
    assert report.findings[0].line == 4
    assert "counterexample" in report.findings[0].message


def test_pr_commenter_inline_and_fallback(tmp_path: Path) -> None:
    from ros2_phys_guard.ai_reviewer import AIReview
    from ros2_phys_guard.pr_commenter import publish_pr_review

    _write(tmp_path, "ctrl.py", "import math\nx = math.sin(yaw_deg)\n")
    report = scan_path(tmp_path)
    reviews = {
        0: AIReview(
            is_true_positive=True,
            explanation="Convert degrees to radians.",
            fixed_code="x = math.sin(math.radians(yaw_deg))",
            model="gemini-3.5-flash-lite",
        )
    }
    calls = []

    def mock_post_ok(url: str, headers: dict, payload: dict):
        calls.append((url, payload))
        return 200, "{}"

    res = publish_pr_review(
        report,
        reviews,
        "summary",
        token="tok",
        pr_context=("Aiman003516/demo", 7, "abc123", str(tmp_path)),
        post_fn=mock_post_ok,
    )
    assert res == "inline_review_posted (1 comments)"
    assert calls[0][1]["comments"][0]["path"] == "ctrl.py"
    assert "```suggestion" in calls[0][1]["comments"][0]["body"]

    # When inline review returns 422 (outside diff hunk), fallback to summary comment
    def mock_post_fallback(url: str, headers: dict, payload: dict):
        if "/reviews" in url:
            return 422, "outside diff"
        return 201, "{}"

    res2 = publish_pr_review(
        report,
        reviews,
        "summary",
        token="tok",
        pr_context=("Aiman003516/demo", 7, "abc123", str(tmp_path)),
        post_fn=mock_post_fallback,
    )
    assert res2 == "summary_comment_posted"


def test_cpp_multiline_clamp_and_test_file_skip(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "src/traversability.cpp",
        """
#include <algorithm>
#include <cmath>
void safe_slope(double dot_val, double norm_len) {
    float cos_angle = std::clamp(
        dot_val / norm_len,
        -1.0f, 1.0f);
    float slope = acos(cos_angle) * 57.295779513;
}
""",
    )
    _write(
        tmp_path,
        "test/integration_test_bad_quat.py",
        "from geometry_msgs.msg import Quaternion\nq = Quaternion(x=0.0, y=0.0, z=0.0, w=0.0)\n",
    )
    report = scan_path(tmp_path)
    assert len(report.findings) == 0


def test_false_positive_hardening_across_smt_python_cpp_urdf_yaml(tmp_path: Path) -> None:
    """Verify SSA if-reassignment, AnnAssign, scalar_first=True, nested C++ parens, brace init, and multi-URDF repos."""
    _write(
        tmp_path,
        "urdf/burger.urdf",
        '<robot name="burger"><link name="base_link"/><link name="wheel_l"/><link name="wheel_r"/>'
        '<joint name="jl" type="continuous"><parent link="base_link"/><child link="wheel_l"/></joint>'
        '<joint name="jr" type="continuous"><parent link="base_link"/><child link="wheel_r"/></joint></robot>',
    )
    _write(
        tmp_path,
        "urdf/waffle.urdf",
        '<robot name="waffle"><link name="w_base"/><link name="w_l"/><link name="w_r"/>'
        '<joint name="wl" type="continuous"><parent link="w_base"/><child link="w_l"/></joint>'
        '<joint name="wr" type="continuous"><parent link="w_base"/><child link="w_r"/></joint></robot>',
    )
    _write(
        tmp_path,
        "config/joints.yaml",
        "arm_controller:\n  ros__parameters:\n    joint_upper_limit_rad: 12.566\n",
    )
    _write(
        tmp_path,
        "safe_node.py",
        """
import math
from scipy.spatial.transform import Rotation

def step_ctrl(raw_dt, dt, sinp, w, x, y, z):
    if dt <= 0.0:
        dt = 1e-6
    vel = 1.0 / dt
    safe_dt: float = max(raw_dt, 1e-6)
    acc = 1.0 / safe_dt
    r = Rotation.from_quat([w, x, y, z], scalar_first=True)
    arr = [max, idx, yaw, new]
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2, sinp)
    else:
        pitch = math.asin(sinp)
    return vel, acc, r, arr, pitch
""",
    )
    _write(
        tmp_path,
        "src/safe_and_brace.cpp",
        """
#include <cmath>
#include <Eigen/Geometry>
#include <tf2/LinearMath/Quaternion.h>

void safe_cpp(double yaw_deg, double sinp, Eigen::Quaterniond eq) {
    double s = std::sin((yaw_deg) * M_PI / 180.0);
    auto c = eq.coeffs();
    double pitch = 0.0;
    if (std::abs(sinp) >= 1.0) {
        pitch = std::copysign(M_PI / 2, sinp);
    } else {
        pitch = std::asin(sinp);
    }
}

void broken_brace(double x, double y, double z, double w) {
    Eigen::Quaterniond q{x, y, z, w};
}

Eigen::Quaterniond from_xyzw_proto(double q_x, double q_y, double q_z, double q_w);
""",
    )
    report = scan_path(tmp_path)
    # ONLY broken_brace CPG001 should fire; from_xyzw_proto must NOT trigger
    assert len(report.findings) == 1
    assert report.findings[0].rule_id == "CPG001"


def test_ancestor_test_dir_not_skipped_and_smt_unmodeled_branch(tmp_path: Path) -> None:
    robot_ws = tmp_path / "test" / "my_robot"
    _write(
        robot_ws,
        "urdf/bot.urdf",
        '<robot name="b"><link name="base_link"/><link name="cam_link"/></robot>',
    )
    _write(
        robot_ws,
        "src/control.py",
        """
def compute(flag, dt_s):
    if custom_sensor_ready(flag):
        dt_s = 0.0
    else:
        dt_s = 0.01
    pose_frame_check = "nonexistent_cam_frame"
    return 1.0 / dt_s, pose_frame_check
""",
    )
    _write(
        robot_ws,
        "src/frame_node.py",
        """
def publish_tf(msg):
    msg.header.frame_id = "bogus_optical_frame"
""",
    )
    rep = scan_path(robot_ws)
    assert rep.files_scanned == 2
    assert any(f.rule_id == "PG007" for f in rep.findings)
    assert any(f.rule_id == "PG003" for f in rep.findings)
    # Also verify standalone check_python_file with ancestor `test` dir does not suppress PG003
    from ros2_phys_guard.checkers.python_checker import check_python_file
    from ros2_phys_guard.urdf_parser import parse_urdf_files

    urdf_info = parse_urdf_files([robot_ws / "urdf" / "bot.urdf"])
    standalone = check_python_file(robot_ws / "src" / "frame_node.py", urdf_info)
    assert any(f.rule_id == "PG003" for f in standalone)

    # Production paths containing substring "test" must NOT be skipped
    for rel_prod in ("src/contest_controller.py", "src/latest_planner.py", "attestation/node.py"):
        _write(
            robot_ws,
            rel_prod,
            """
def pub_fn(msg):
    msg.header.frame_id = "bogus_optical_frame"
""",
        )
    rep_sub = scan_path(robot_ws)
    assert rep_sub.files_scanned == 5
    flagged_files = {Path(f.file_path).name for f in rep_sub.findings if f.rule_id == "PG003"}
    assert {"contest_controller.py", "latest_planner.py", "node.py"}.issubset(flagged_files)


def test_xacro_macro_dtd_rejected_and_unmodeled_early_exit_z3(tmp_path: Path) -> None:
    """URDF parser must reject DOCTYPE/ENTITY inside <xacro:macro> and Z3 must preserve surviving else constraints."""
    import ast
    from ros2_phys_guard.smt_prover import check_python_smt
    from ros2_phys_guard.urdf_parser import parse_urdf_files

    crafted = tmp_path / "evil.urdf.xacro"
    crafted.write_text(
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE robot [ <!ENTITY xxe "pwned"> ]>\n'
        '<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="bot">\n'
        '  <xacro:macro name="arm"><link name="&xxe;_link"/></xacro:macro>\n'
        '</robot>\n',
        encoding="utf-8",
    )
    info = parse_urdf_files([crafted])
    # Fallback regex ignores entity expansion `&xxe;_link` vs ET parse; critically ET did NOT expand &xxe; -> "pwned_link"
    assert "pwned_link" not in info.links
    assert "pwned_link" not in info.macro_parameterized_links

    src = """
def compute(flag):
    if custom_ready(flag):
        return 0.0
    else:
        dt = 0.02
    return 1.0 / dt
"""
    assert check_python_smt(ast.parse(src), "early_exit.py", src.splitlines()) == []


