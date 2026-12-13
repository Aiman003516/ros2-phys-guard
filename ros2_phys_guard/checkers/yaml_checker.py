"""YAML configuration checker for ROS 2 frame names and unit sanity."""

from __future__ import annotations

import difflib
import math
from pathlib import Path
from typing import Any, List, Optional, Set, Tuple

import yaml

from ros2_phys_guard.models import Category, Finding, Severity, URDFInfo
from ros2_phys_guard.urdf_parser import STANDARD_ROS_FRAMES

_FRAME_KEY_SUFFIXES = ("frame_id", "child_frame_id", "_frame")
_SKIP_FRAME_KEYS = frozenset({"use_sim_time", "grab_frame_rate", "pub_frame_rate"})


def _is_test_path(path: Path, root: Optional[Path] = None) -> bool:
    if root is not None:
        try:
            parts = {p.lower() for p in path.relative_to(root).parts[:-1]}
        except ValueError:
            parts = set()
    else:
        parts = {p.lower() for p in path.parts[:-1]}
    return bool(parts & {"test", "tests", "testing"}) or path.name.lower().startswith("test_")


def _walk_yaml(obj: Any, prefix: str = "") -> List[Tuple[str, Any]]:
    """Flatten nested YAML mappings into (key_path, leaf_value) pairs."""
    items: List[Tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            full = f"{prefix}.{key_str}" if prefix else key_str
            if isinstance(v, (dict, list)):
                items.extend(_walk_yaml(v, full))
            else:
                items.append((full, v))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            if isinstance(v, (dict, list)):
                items.extend(_walk_yaml(v, f"{prefix}[{idx}]"))
    return items


def check_yaml_file(path: Path, urdf: URDFInfo, root: Optional[Path] = None) -> List[Finding]:
    """Inspect ROS 2 YAML parameter files for unknown frame names and radian sanity."""
    if _is_test_path(path, root=root):
        return []
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        raw_lines = raw_text.splitlines()
        docs = list(yaml.safe_load_all(raw_text))
    except (OSError, yaml.YAMLError):
        return []

    findings: List[Finding] = []
    allowed_frames: Set[str] = urdf.links | STANDARD_ROS_FRAMES
    can_check_urdf = urdf.has_urdf and len(urdf.links) >= 2

    def find_line(key_leaf: str, val_str: str) -> int:
        for i, ln in enumerate(raw_lines, 1):
            if key_leaf in ln and val_str in ln and not ln.lstrip().startswith("#"):
                return i
        return 1

    for doc in docs:
        if not isinstance(doc, dict):
            continue
        for key_path, val in _walk_yaml(doc):
            leaf = key_path.split(".")[-1].split("[")[0]
            leaf_l = leaf.lower()
            if leaf_l in _SKIP_FRAME_KEYS:
                continue

            # 1) Frame existence check against repository URDF (>= 2 links)
            if can_check_urdf and isinstance(val, str) and leaf_l.endswith(_FRAME_KEY_SUFFIXES):
                clean = val.strip().lstrip("/")
                if clean and "${" not in clean and "$(" not in clean and clean not in allowed_frames:
                    matches = difflib.get_close_matches(clean, sorted(allowed_frames), n=1, cutoff=0.65)
                    hint = f" Did you mean `{matches[0]}`?" if matches else ""
                    if matches or len(clean) >= 3:
                        findings.append(
                            Finding(
                                rule_id="YPG003",
                                severity=Severity.MEDIUM if not matches else Severity.HIGH,
                                category=Category.FRAME,
                                file_path=str(path),
                                line=find_line(leaf, val),
                                message=f"YAML key `{key_path}` sets frame `{val}`, which is absent from URDF/Xacro links.{hint}",
                                suggestion="Ensure parameter frame names match your URDF `<link name=...>` definitions.",
                            )
                        )

            # 2) Radian bound sanity check: flag single-turn orientation/yaw keys storing degrees (> 2*pi), allowing multi-turn joints up to +/-8*pi
            is_multi_turn_joint_key = any(t in key_path.lower() for t in ("joint", "limit", "upper", "lower", "wheel"))
            max_rad_bound = (8.0 * math.pi + 0.1) if is_multi_turn_joint_key else (2.0 * math.pi + 0.05)
            if (leaf_l.endswith("_rad") or leaf_l.endswith("_radians")) and isinstance(val, (int, float)) and not isinstance(val, bool):
                if abs(float(val)) > max_rad_bound:
                    findings.append(
                        Finding(
                            rule_id="YPG004",
                            severity=Severity.HIGH,
                            category=Category.UNIT,
                            file_path=str(path),
                            line=find_line(leaf, str(val)),
                            message=f"YAML key `{key_path}` implies radians but holds `{val}` (|val| > 2*pi; looks like degrees).",
                            suggestion="Convert angle value to radians (ROS REP-103) or rename parameter suffix to `_deg`.",
                        )
                    )

    return findings
