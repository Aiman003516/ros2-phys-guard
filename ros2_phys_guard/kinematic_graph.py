"""URDF/Xacro kinematic tree graph builder and per-model reachability prover."""

from __future__ import annotations

from collections import deque
from typing import Dict, Iterable, List, Set, Tuple

from ros2_phys_guard.models import Category, Finding, Severity, URDFInfo


class KinematicGraph:
    """Undirected & directed kinematic graph built from URDF `<joint>` parent-child links."""

    def __init__(
        self,
        urdf: URDFInfo,
        links_override: Iterable[str] | None = None,
        joints_override: Iterable[Tuple[str, str, str]] | None = None,
    ) -> None:
        self.urdf = urdf
        links = urdf.links if links_override is None else set(links_override)
        joints = urdf.joints if joints_override is None else list(joints_override)
        self.undirected: Dict[str, Set[str]] = {link: set() for link in links}
        self.directed_children: Dict[str, Set[str]] = {link: set() for link in links}
        self.parents: Dict[str, Set[str]] = {link: set() for link in links}

        for _, parent, child in joints:
            self.undirected.setdefault(parent, set()).add(child)
            self.undirected.setdefault(child, set()).add(parent)
            self.directed_children.setdefault(parent, set()).add(child)
            self.parents.setdefault(child, set()).add(parent)

    def connected_components(self) -> List[List[str]]:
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
    """Verify per-URDF connectivity so multi-robot repositories (`burger.urdf` + `waffle.urdf`) don't trigger FPs."""
    if not urdf.has_urdf or not urdf.joints or len(urdf.links) < 3:
        return []

    findings: List[Finding] = []
    # Check each standalone URDF model that declares both >=3 links and >=1 joint independently
    model_entries: List[Tuple[str, Set[str], List[Tuple[str, str, str]]]] = []
    if urdf.per_file_models:
        for fpath, (flinks, fjoints) in urdf.per_file_models.items():
            if len(flinks) >= 3 and len(fjoints) >= 1 and ".xacro" not in fpath.lower():
                model_entries.append((fpath, flinks, fjoints))

    if not model_entries:
        model_entries = [(urdf.source_files[0], urdf.links, urdf.joints)]

    for target_file, m_links, m_joints in model_entries:
        graph = KinematicGraph(urdf, links_override=m_links, joints_override=m_joints)
        comps = graph.connected_components()
        if len(comps) <= 1:
            continue
        main_root = comps[0][0]
        for island in comps[1:]:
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
