"""C++ structural checker for ROS 2 Eigen/tf2 quaternions, frames, and physical units."""

from __future__ import annotations

import difflib
import math
import re
from pathlib import Path
from typing import List, Optional, Set, Tuple

from ros2_phys_guard.kinematic_graph import KinematicGraph
from ros2_phys_guard.models import Category, Finding, Severity, URDFInfo
from ros2_phys_guard.urdf_parser import STANDARD_ROS_FRAMES

# Structural patterns scoped cleanly to C++ robotics code
_FRAME_ASSIGN_RE = re.compile(
    r"""(?:\.|->)\s*(child_frame_id|frame_id)\s*=\s*"([^"]+)"\s*;"""
)
_LOOKUP_TF_RE = re.compile(
    r'''\b(?:lookupTransform|canTransform)\s*\(\s*"([^"]+)"\s*,\s*"([^"]+)"'''
)
_EIGEN_QUAT_CTOR_RE = re.compile(
    r"""\bEigen::Quaternion[df]\s+\w+\s*\(\s*([^;()]+)\s*\)\s*;"""
)
_TF2_QUAT_CTOR_RE = re.compile(
    r"""\btf2::Quaternion\s+\w+\s*\(\s*([^;()]+)\s*\)\s*;"""
)
_CPP_TRIG_RE = re.compile(
    r"""\b(?:std::)?(sin|cos|tan|setRPY)\s*\(\s*([^)]+)\)"""
)
_CPP_ARC_RE = re.compile(
    r"""\b(?:std::)?(asin|acos)\s*\(\s*([^)]+)\)"""
)
_DEG_VAR_RE = re.compile(r"""\b([A-Za-z_]\w*_(?:deg|degrees))\b""")
_CONV_GUARD_RE = re.compile(r"""(?:from_degrees|deg2rad|M_PI\s*/\s*180|180(?:\.0)?\s*/\s*M_PI|0\.01745)""")


def _strip_cpp_comments(lines: List[str]) -> List[str]:
    """Strip single-line `//` and block `/* ... */` comments while preserving exact line numbers."""
    out: List[str] = []
    in_block = False
    for line in lines:
        res: List[str] = []
        i = 0
        n = len(line)
        in_str = False
        while i < n:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < n else ""
            if in_block:
                if ch == "*" and nxt == "/":
                    in_block = False
                    i += 2
                    continue
                i += 1
                continue
            if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                in_str = not in_str
                res.append(ch)
                i += 1
                continue
            if not in_str and ch == "/" and nxt == "/":
                break
            if not in_str and ch == "/" and nxt == "*":
                in_block = True
                i += 2
                continue
            res.append(ch)
            i += 1
        out.append("".join(res))
    return out


def _parse_float_list(args_str: str) -> Optional[List[float]]:
    parts = [p.strip().rstrip("fF") for p in args_str.split(",")]
    if len(parts) != 4:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


def check_cpp_file(path: Path, urdf: URDFInfo) -> List[Finding]:
    """Run deterministic structural checks on a C++ ROS 2 source or header file."""
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    clean_lines = _strip_cpp_comments(raw_lines)
    full_clean = "\n".join(clean_lines)
    findings: List[Finding] = []
    seen: Set[Tuple[str, int, str]] = set()
    allowed_frames = urdf.links | STANDARD_ROS_FRAMES
    kinematic_graph = KinematicGraph(urdf) if (urdf.has_urdf and urdf.joints) else None

    uses_eigen_quat = "Eigen::Quaternion" in full_clean
    uses_tf2_quat = "tf2::Quaternion" in full_clean

    def emit(rule_id: str, sev: Severity, cat: Category, lineno: int, msg: str, sug: str) -> None:
        key = (rule_id, lineno, msg)
        if key in seen:
            return
        seen.add(key)
        snippet = raw_lines[lineno - 1].strip() if 1 <= lineno <= len(raw_lines) else ""
        findings.append(
            Finding(
                rule_id=rule_id,
                severity=sev,
                category=cat,
                file_path=str(path),
                line=lineno,
                message=msg,
                suggestion=sug,
                snippet=snippet,
            )
        )

    def check_frame(frame: str, lineno: int, ctx: str) -> None:
        clean = frame.lstrip("/")
        is_test = any(p.lower() in ("test", "tests") for p in path.parts) or path.name.lower().startswith("test_")
        if not clean or not urdf.has_urdf or len(urdf.links) < 2 or is_test or clean in allowed_frames:
            return
        matches = difflib.get_close_matches(clean, sorted(allowed_frames), n=1, cutoff=0.6)
        hint = f" Did you mean `{matches[0]}`?" if matches else ""
        emit(
            "CPG003",
            Severity.HIGH,
            Category.FRAME,
            lineno,
            f"Coordinate frame `{frame}` in {ctx} not found in repository URDF/Xacro links.{hint}",
            "Align frame_id with the URDF `<link name=...>` definition.",
        )

    for idx, line in enumerate(clean_lines, start=1):
        # 1) Frame checks
        for m in _FRAME_ASSIGN_RE.finditer(line):
            check_frame(m.group(2), idx, f"`.{m.group(1)}`")

        for m in _LOOKUP_TF_RE.finditer(line):
            f_tgt, f_src = m.group(1), m.group(2)
            if f_tgt == f_src:
                emit(
                    "CPG003",
                    Severity.MEDIUM,
                    Category.FRAME,
                    idx,
                    f"Self-transform lookup between identical frames (`{f_tgt}` -> `{f_src}`).",
                    "Check target_frame and source_frame arguments.",
                )
            check_frame(f_tgt, idx, "`lookupTransform` target")
            check_frame(f_src, idx, "`lookupTransform` source")
            if (
                kinematic_graph is not None
                and f_tgt != f_src
                and f_tgt.lstrip("/") in urdf.links
                and f_src.lstrip("/") in urdf.links
                and not kinematic_graph.are_connected(f_tgt, f_src)
            ):
                emit(
                    "CPG006",
                    Severity.CRITICAL,
                    Category.KINEMATIC_GRAPH,
                    idx,
                    f"Disconnected URDF kinematic path: `{f_tgt}` and `{f_src}` belong to separate joint components.",
                    "Connect target and source links in your URDF/Xacro joint hierarchy.",
                )

        # 2) Eigen::Quaternion(w, x, y, z) vs tf2::Quaternion(x, y, z, w) order trap
        for m in _EIGEN_QUAT_CTOR_RE.finditer(line):
            args_str = m.group(1)
            parts = [p.strip() for p in args_str.split(",")]
            if len(parts) == 4:
                lower = [p.lower().split(".")[-1].split("->")[-1] for p in parts]
                if (lower[0].endswith("x") and lower[3].endswith("w")) or lower == ["x", "y", "z", "w"]:
                    emit(
                        "CPG001",
                        Severity.CRITICAL,
                        Category.QUATERNION,
                        idx,
                        "`Eigen::Quaternion` constructor takes `(w, x, y, z)` (w FIRST), but arguments are ordered `(x, y, z, w)`!",
                        "Reorder constructor arguments to `Eigen::Quaterniond(w, x, y, z)`.",
                    )
                nums = _parse_float_list(args_str)
                if nums is not None:
                    norm = math.sqrt(sum(v * v for v in nums))
                    if norm < 1e-9 or abs(norm - 1.0) > 1e-3:
                        emit(
                            "CPG002",
                            Severity.HIGH,
                            Category.QUATERNION,
                            idx,
                            f"`Eigen::Quaternion` literal {nums} has non-unit norm ({norm:.4f}).",
                            "Call `.normalize()` on the Eigen quaternion before converting to rotation/ROS msg.",
                        )

        for m in _TF2_QUAT_CTOR_RE.finditer(line):
            args_str = m.group(1)
            parts = [p.strip() for p in args_str.split(",")]
            if len(parts) == 4:
                lower = [p.lower().split(".")[-1].split("->")[-1] for p in parts]
                if (lower[0].endswith("w") and lower[3].endswith("z")) or lower == ["w", "x", "y", "z"]:
                    emit(
                        "CPG001",
                        Severity.CRITICAL,
                        Category.QUATERNION,
                        idx,
                        "`tf2::Quaternion` constructor takes `(x, y, z, w)` (w LAST), but arguments appear ordered `(w, x, y, z)`!",
                        "Reorder constructor arguments to `tf2::Quaternion(x, y, z, w)`.",
                    )
                nums = _parse_float_list(args_str)
                if nums is not None:
                    norm = math.sqrt(sum(v * v for v in nums))
                    if norm < 1e-9 or abs(norm - 1.0) > 1e-3:
                        emit(
                            "CPG002",
                            Severity.HIGH,
                            Category.QUATERNION,
                            idx,
                            f"`tf2::Quaternion` literal {nums} has non-unit norm ({norm:.4f}).",
                            "Call `.normalize()` on the `tf2::Quaternion`.",
                        )

        # Eigen .coeffs() trap when both Eigen and tf2 appear
        if uses_eigen_quat and uses_tf2_quat and ".coeffs()" in line:
            emit(
                "CPG001",
                Severity.MEDIUM,
                Category.QUATERNION,
                idx,
                "Both `Eigen::Quaternion` and `tf2::Quaternion` are used with `.coeffs()`: note Eigen ctor is `(w,x,y,z)` while `.coeffs()` returns `(x,y,z,w)`.",
                "Verify component indices `[0..3]` carefully (`coeffs()(3)` is `w`).",
            )

        # 3) Unit check: deg variables in trig or setRPY without conversion
        for m in _CPP_TRIG_RE.finditer(line):
            fn_name, arg_str = m.group(1), m.group(2)
            if not _CONV_GUARD_RE.search(arg_str):
                deg_match = _DEG_VAR_RE.search(arg_str)
                if deg_match:
                    emit(
                        "CPG004",
                        Severity.CRITICAL,
                        Category.UNIT,
                        idx,
                        f"Degree variable `{deg_match.group(1)}` passed to radian function `{fn_name}(...)` without conversion.",
                        f"Convert via `angles::from_degrees({deg_match.group(1)})` or `* M_PI / 180.0`.",
                    )

        # 4) Numerical safety: unclamped std::asin / std::acos on quaternion/euler expression
        for m in _CPP_ARC_RE.finditer(line):
            fn_name, arg_str = m.group(1), m.group(2)
            arg_clean = arg_str.strip()
            arg_l = arg_clean.lower()
            nearby = "\n".join(clean_lines[max(0, idx - 8):idx])
            has_clamp = bool(
                re.search(r"""(?:std::)?(?:clamp|clip|min|max|fmin|fmax)\s*\(""", arg_clean)
                or re.search(rf"""\b{re.escape(arg_clean)}\s*=\s*(?:std::)?(?:clamp|clip|min|max|fmin|fmax)\b""", nearby)
                or re.search(rf"""(?:std::)?(?:clamp|clip|min|max|fmin|fmax)\s*\([^;]*\b{re.escape(arg_clean)}\b""", nearby)
            )
            if not has_clamp and any(tok in arg_l or tok in nearby.lower() for tok in ("sinp", "cosp", "quat", "euler", ".w", ".x", ".y", ".z")):
                emit(
                    "CPG005",
                    Severity.HIGH,
                    Category.QUATERNION,
                    idx,
                    f"Unclamped `{fn_name}({arg_str.strip()})` in quaternion/Euler math can yield NaN on floating-point overshoot beyond [-1, 1].",
                    f"Clamp input via `std::clamp({arg_str.strip()}, -1.0, 1.0)` before calling `{fn_name}`.",
                )

    return findings
