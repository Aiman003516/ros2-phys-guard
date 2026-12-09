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


