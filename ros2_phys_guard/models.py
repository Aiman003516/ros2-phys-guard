"""Data models for PhysGuard findings, URDF graphs, and scan reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class Severity(str, Enum):
    """Severity levels ordered from highest impact to lowest."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Category(str, Enum):
    """Domain verification categories for robotics and physical-AI code."""

    QUATERNION = "quaternion"
    FRAME = "coordinate_frame"
    UNIT = "physical_unit"
    KINEMATIC_GRAPH = "kinematic_graph"
    CONTROL_SMT = "control_smt"


@dataclass(frozen=True)
class Finding:
    """Single deterministic finding emitted by an AST or URDF analyzer."""

    rule_id: str
    severity: Severity
    category: Category
    file_path: str
    line: int
    message: str
    suggestion: str
    snippet: str = ""
    confidence: str = "deterministic"


@dataclass
class URDFInfo:
    """Extracted coordinate frame topology from URDF/Xacro files."""

    links: Set[str] = field(default_factory=set)
    joints: List[Tuple[str, str, str]] = field(default_factory=list)  # (name, parent, child)
    source_files: List[str] = field(default_factory=list)
    macro_parameterized_links: Set[str] = field(default_factory=set)
    per_file_models: Dict[str, Tuple[Set[str], List[Tuple[str, str, str]]]] = field(default_factory=dict)

    @property
    def has_urdf(self) -> bool:
        return bool(self.source_files)


@dataclass
class ScanReport:
    """Aggregated result of scanning a ROS 2 repository or directory."""

    root_path: str
    files_scanned: int
    urdf: URDFInfo
    findings: List[Finding] = field(default_factory=list)

    @property
    def blocking_count(self) -> int:
        return sum(1 for f in self.findings if f.severity in (Severity.CRITICAL, Severity.HIGH))

    def summary_by_severity(self) -> Dict[str, int]:
        counts = {s.value: 0 for s in Severity}
        for f in self.findings:
            counts[f.severity.value] += 1
        return counts
