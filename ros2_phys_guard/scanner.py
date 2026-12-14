"""Workspace scanner orchestrating URDF discovery and Python/C++ physical checks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List

from ros2_phys_guard.checkers.cpp_checker import check_cpp_file
from ros2_phys_guard.checkers.python_checker import check_python_file
from ros2_phys_guard.checkers.yaml_checker import check_yaml_file
from ros2_phys_guard.kinematic_graph import check_urdf_topology
from ros2_phys_guard.models import Finding, ScanReport, Severity, URDFInfo
from ros2_phys_guard.urdf_parser import parse_urdf_files

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        "build",
        "install",
        "log",
        "node_modules",
        ".pytest_cache",
    }
)

_CPP_EXTS = frozenset({".cpp", ".cc", ".cxx", ".hpp", ".hh", ".h"})
_YAML_EXTS = frozenset({".yaml", ".yml"})
_URDF_EXTS = frozenset({".urdf", ".xacro"})

_SEVERITY_RANK = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
}


def _relative_parts(path: Path, root: Path | None) -> tuple[str, ...]:
    if root is None:
        return path.parts
    try:
        return path.relative_to(root).parts
    except ValueError:
        return (path.name,)


def _is_test_file(path: Path, root: Path | None = None) -> bool:
    """Return True if relative path under `root` lives in a test directory or is a test file."""
    rel_dir_parts = {p.lower() for p in _relative_parts(path, root)[:-1]}
    if rel_dir_parts & {"test", "tests", "testing"}:
        return True
    stem = path.stem.lower()
    return stem.startswith(("test_", "integration_test_")) or stem.endswith("_test")


def _iter_files(root: Path, include_tests: bool = False) -> Iterable[Path]:
    """Yield source and URDF files under root while pruning build/cache (and optional test) paths."""
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIRS and (include_tests or d.lower() not in {"test", "tests", "testing"})
        ]
        for fname in filenames:
            p = Path(dirpath) / fname
            if not include_tests and _is_test_file(p, root):
                continue
            yield p


def scan_path(
    target: Path,
    extra_urdf_paths: List[Path] | None = None,
    include_tests: bool = False,
) -> ScanReport:
    """Scan a ROS 2 repository or file and return deterministic physical-semantics findings."""
    all_files = list(_iter_files(target, include_tests=include_tests))
    urdf_files = [p for p in all_files if p.suffix.lower() in _URDF_EXTS]
    if extra_urdf_paths:
        urdf_files.extend(extra_urdf_paths)

    urdf_info: URDFInfo = parse_urdf_files(urdf_files)
    findings: List[Finding] = list(check_urdf_topology(urdf_info))
    scanned_count = 0

    for p in all_files:
        ext = p.suffix.lower()
        if ext == ".py":
            scanned_count += 1
            findings.extend(check_python_file(p, urdf_info, root=target))
        elif ext in _CPP_EXTS:
            scanned_count += 1
            findings.extend(check_cpp_file(p, urdf_info, root=target))
        elif ext in _YAML_EXTS:
            scanned_count += 1
            findings.extend(check_yaml_file(p, urdf_info, root=target))

    findings.sort(key=lambda f: (_SEVERITY_RANK[f.severity], f.file_path, f.line))
    return ScanReport(
        root_path=str(target),
        files_scanned=scanned_count,
        urdf=urdf_info,
        findings=findings,
    )
