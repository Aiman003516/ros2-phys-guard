"""URDF / Xacro coordinate-frame extractor for ROS 2 workspaces."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, List, Set, Tuple

from ros2_phys_guard.models import URDFInfo

STANDARD_ROS_FRAMES = frozenset(
    {
        "map",
        "odom",
        "world",
        "earth",
        "base_link",
        "base_footprint",
    }
)

_LINK_TAG_RE = re.compile(r"<link\b[^>]*\bname\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
_JOINT_PARENT_RE = re.compile(r"<parent\b[^>]*\blink\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
_JOINT_CHILD_RE = re.compile(r"<child\b[^>]*\blink\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
_XACRO_VAR_RE = re.compile(r"\$\{[^}]+\}")


def _strip_prefix(name: str) -> str:
    """Strip common xacro prefix placeholders like '${namespace}base_link' or '${prefix}wrist_link'."""
    cleaned = _XACRO_VAR_RE.sub("", name.strip())
    return cleaned.lstrip("_/").strip()


def _safe_xml_fromstring(text: str) -> ET.Element:
    """Parse XML text after rejecting DTD/ENTITY expansion declarations."""
    if re.search(r"<!(?:DOCTYPE|ENTITY)\b", text, re.IGNORECASE):
        raise ET.ParseError("Blocked DOCTYPE/ENTITY declaration")
    return ET.fromstring(text)


def parse_urdf_files(paths: Iterable[Path]) -> URDFInfo:
    """Parse all `.urdf` and `.xacro` files to extract coordinate frames and per-file joint topologies."""
    info = URDFInfo()
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        info.source_files.append(str(path))
        file_links: Set[str] = set()
        file_joints: List[Tuple[str, str, str]] = []
        parsed_xml = False
        try:
            root = _safe_xml_fromstring(text)
            parsed_xml = True
            for link in root.iter():
                if link.tag.endswith("link"):
                    name = link.attrib.get("name")
                    cleaned = _strip_prefix(name) if name else ""
                    if cleaned and "$(" not in cleaned:
                        info.links.add(cleaned)
                        file_links.add(cleaned)
                elif link.tag.endswith("joint"):
                    j_name = link.attrib.get("name", "unnamed")
                    parent = ""
                    child = ""
                    for elem in link:
                        if elem.tag.endswith("parent"):
                            parent = elem.attrib.get("link", "")
                        elif elem.tag.endswith("child"):
                            child = elem.attrib.get("link", "")
                    p_clean = _strip_prefix(parent) if parent else ""
                    c_clean = _strip_prefix(child) if child else ""
                    if parent and not p_clean and c_clean:
                        info.macro_parameterized_links.add(c_clean)
                    if p_clean and "$(" not in p_clean:
                        info.links.add(p_clean)
                        file_links.add(p_clean)
                    if c_clean and "$(" not in c_clean:
                        info.links.add(c_clean)
                        file_links.add(c_clean)
                    if p_clean and c_clean:
                        edge = (j_name, p_clean, c_clean)
                        info.joints.append(edge)
                        file_joints.append(edge)
        except ET.ParseError:
            parsed_xml = False

        if not parsed_xml or ".xacro" in path.name.lower() or not file_links:
            for match in _LINK_TAG_RE.finditer(text):
                cleaned = _strip_prefix(match.group(1))
                if cleaned and "$(" not in cleaned:
                    info.links.add(cleaned)
                    file_links.add(cleaned)
            for match in _JOINT_PARENT_RE.finditer(text):
                cleaned = _strip_prefix(match.group(1))
                if cleaned and "$(" not in cleaned:
                    info.links.add(cleaned)
                    file_links.add(cleaned)
            for match in _JOINT_CHILD_RE.finditer(text):
                cleaned = _strip_prefix(match.group(1))
                if cleaned and "$(" not in cleaned:
                    info.links.add(cleaned)
                    file_links.add(cleaned)

        if "<xacro:macro" in text.lower():
            try:
                root_m = _safe_xml_fromstring(text)
                for elem in root_m.iter():
                    if elem.tag.endswith("macro"):
                        for sub in elem.iter():
                            if sub.tag.endswith("link"):
                                lname = _strip_prefix(sub.attrib.get("name", ""))
                                if lname:
                                    info.macro_parameterized_links.add(lname)
            except ET.ParseError:
                for match in _LINK_TAG_RE.finditer(text):
                    lname = _strip_prefix(match.group(1))
                    if lname:
                        info.macro_parameterized_links.add(lname)

        info.per_file_models[str(path)] = (file_links, file_joints)

    return info
