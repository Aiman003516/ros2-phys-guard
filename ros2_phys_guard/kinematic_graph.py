"""URDF/Xacro kinematic tree graph builder and reachability prover."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Set

from ros2_phys_guard.models import Category, Finding, Severity, URDFInfo


class KinematicGraph:
    """Undirected & directed kinematic graph built from URDF `<joint>` parent-child links."""

    def __init__(self, urdf: URDFInfo) -> None:
        self.urdf = urdf
        self.undirected: Dict[str, Set[str]] = {link: set() for link in urdf.links}
        self.directed_children: Dict[str, Set[str]] = {link: set() for link in urdf.links}
        self.parents: Dict[str, Set[str]] = {link: set() for link in urdf.links}

        for _, parent, child in urdf.joints:
            self.undirected.setdefault(parent, set()).add(child)
            self.undirected.setdefault(child, set()).add(parent)
            self.directed_children.setdefault(parent, set()).add(child)
            self.parents.setdefault(child, set()).add(parent)

    def connected_components(self) -> List[List[str]]:
        """Return sorted connected link components across the URDF joint graph."""
        visited: Set[str] = set()
        components: List[List[str]] = []
        for link in sorted(self.undirected):
            if link in visited:
                continue
            comp: List[str] = []
            q: deque[str] = deque([link])
            visited.add(link)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nb in sorted(self.undirected.get(cur, ())):
                    if nb not in visited:
                        visited.add(nb)
                        q.append(nb)
            components.append(comp)
        components.sort(key=len, reverse=True)
        return components

    def are_connected(self, frame_a: str, frame_b: str) -> bool:
        """Return True if frame_a and frame_b share an undirected URDF joint path."""
        a = frame_a.lstrip("/")
        b = frame_b.lstrip("/")
        if a == b:
            return True
        if a not in self.undirected or b not in self.undirected:
            return False
        visited: Set[str] = {a}
        q: deque[str] = deque([a])
        while q:
            cur = q.popleft()
            if cur == b:
                return True
            for nb in self.undirected.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        return False


def check_urdf_topology(urdf: URDFInfo) -> List[Finding]:
    """Verify that parsed URDF/Xacro files form a single connected kinematic tree without orphan links."""
    if not urdf.has_urdf or not urdf.joints or len(urdf.links) < 3:
        return []

    graph = KinematicGraph(urdf)
    comps = graph.connected_components()
    if len(comps) <= 1:
        return []

    main_root = comps[0][0]
    findings: List[Finding] = []
    target_file = urdf.source_files[0]
    for island in comps[1:]:
        # Skip islands composed solely of <xacro:macro> parameterized subtrees mounted at runtime
        if set(island).issubset(urdf.macro_parameterized_links):
            continue
        sample = ", ".join(island[:4])
        findings.append(
            Finding(
                rule_id="UG001",
                severity=Severity.HIGH,
                category=Category.KINEMATIC_GRAPH,
                file_path=target_file,
                line=1,
                message=(
                    f"Disconnected URDF kinematic island ({sample}) has no `<joint>` path "
                    f"to the primary robot tree (`{main_root}`)."
                ),
                suggestion="Connect the orphan link(s) to the robot tree with a `<joint parent=... child=...>`.",
            )
        )
    return findings
