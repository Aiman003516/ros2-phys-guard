"""C++ AST checker using tree-sitter-cpp for ROS 2 Eigen/tf2 quaternions, frames, and physical units."""

from __future__ import annotations

import difflib
import math
import re
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple

import tree_sitter_cpp
from tree_sitter import Language, Node, Parser

from ros2_phys_guard.kinematic_graph import KinematicGraph
from ros2_phys_guard.models import Category, Finding, Severity, URDFInfo
from ros2_phys_guard.urdf_parser import STANDARD_ROS_FRAMES

_CPP_LANGUAGE = Language(tree_sitter_cpp.language())
_DEG_VAR_RE = re.compile(r"\b([A-Za-z_]\w*_(?:deg|degrees))\b")
_CONV_GUARD_RE = re.compile(
    r"(?:from_degrees|deg2rad|(?:M_PI|std::numbers::pi(?:_v<[^>]+>)?)\s*/\s*180(?:\.0)?|/\s*180(?:\.0)?\s*\*\s*(?:M_PI|std::numbers::pi(?:_v<[^>]+>)?)|0\.01745)"
)
_CLAMP_CALL_RE = re.compile(r"\b(?:std::)?(?:clamp|clip|min|max|fmin|fmax)\s*\(")


def _walk_ts(root: Node) -> Iterable[Node]:
    stack: List[Node] = [root]
    while stack:
        cur = stack.pop()
        yield cur
        for ch in reversed(cur.children):
            stack.append(ch)


def _node_text(node: Optional[Node], src_bytes: bytes) -> str:
    if node is None:
        return ""
    return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _leaf_ident(expr_txt: str) -> str:
    clean = expr_txt.strip().lower()
    clean = clean.split(".")[-1].split("->")[-1].strip()
    return clean


def _is_quat_axis(tok: str, axis: str) -> bool:
    t = tok.lower().strip()
    return t in (axis, f"q{axis}") or t.endswith(f"_{axis}")


def _parse_float_parts(args_list: List[str]) -> Optional[List[float]]:
    if len(args_list) != 4:
        return None
    try:
        return [float(p.strip().rstrip("fFlL")) for p in args_list]
    except ValueError:
        return None


def _strip_quotes(raw: str) -> Optional[str]:
    s = raw.strip()
    if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
        return s[1:-1]
    return None


def _split_top_args(raw_list_node: Optional[Node], src_bytes: bytes) -> List[str]:
    if raw_list_node is None:
        return []
    return [_node_text(ch, src_bytes).strip() for ch in raw_list_node.children if ch.is_named]


def _rel_dir_parts(path: Path, root: Optional[Path]) -> Set[str]:
    if root is None:
        return {p.lower() for p in path.parts[:-1]}
    try:
        return {p.lower() for p in path.relative_to(root).parts[:-1]}
    except ValueError:
        return set()


def check_cpp_file(path: Path, urdf: URDFInfo, root: Optional[Path] = None) -> List[Finding]:
    """Run deterministic tree-sitter-cpp checks on a ROS 2 C++ source or header file."""
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    raw_lines = raw_text.splitlines()
    src_bytes = raw_text.encode("utf-8", errors="replace")
    parser = Parser(_CPP_LANGUAGE)
    tree = parser.parse(src_bytes)

    findings: List[Finding] = []
    seen: Set[Tuple[str, int, str]] = set()
    allowed_frames = urdf.links | STANDARD_ROS_FRAMES
    kinematic_graph = KinematicGraph(urdf) if (urdf.has_urdf and urdf.joints) else None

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
        is_test = bool(_rel_dir_parts(path, root) & {"test", "tests", "testing"}) or path.name.lower().startswith("test_")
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

    def check_quat_args(is_eigen: bool, args: List[str], lineno: int) -> None:
        if len(args) != 4:
            return
        lower = [_leaf_ident(a) for a in args]
        if is_eigen:
            if (_is_quat_axis(lower[0], "x") and _is_quat_axis(lower[3], "w")) or lower == ["x", "y", "z", "w"]:
                emit(
                    "CPG001",
                    Severity.CRITICAL,
                    Category.QUATERNION,
                    lineno,
                    "`Eigen::Quaternion` constructor takes `(w, x, y, z)` (w FIRST), but arguments are ordered `(x, y, z, w)`!",
                    "Reorder constructor arguments to `Eigen::Quaterniond(w, x, y, z)`.",
                )
        else:
            if (_is_quat_axis(lower[0], "w") and _is_quat_axis(lower[3], "z")) or lower == ["w", "x", "y", "z"]:
                emit(
                    "CPG001",
                    Severity.CRITICAL,
                    Category.QUATERNION,
                    lineno,
                    "`tf2::Quaternion` constructor takes `(x, y, z, w)` (w LAST), but arguments appear ordered `(w, x, y, z)`!",
                    "Reorder constructor arguments to `tf2::Quaternion(x, y, z, w)`.",
                )
        nums = _parse_float_parts(args)
        if nums is not None:
            norm = math.sqrt(sum(v * v for v in nums))
            if norm < 1e-9 or abs(norm - 1.0) > 1e-3:
                lib = "Eigen::Quaternion" if is_eigen else "tf2::Quaternion"
                fix = "Call `.normalize()` on the Eigen quaternion before converting to rotation/ROS msg." if is_eigen else "Call `.normalize()` on the `tf2::Quaternion`."
                emit(
                    "CPG002",
                    Severity.HIGH,
                    Category.QUATERNION,
                    lineno,
                    f"`{lib}` literal {nums} has non-unit norm ({norm:.4f}).",
                    fix,
                )

    for node in _walk_ts(tree.root_node):
        # 1) Frame assignments: msg.header.frame_id = "..."
        if node.type == "assignment_expression":
            left = _node_text(node.child_by_field_name("left"), src_bytes)
            right = _strip_quotes(_node_text(node.child_by_field_name("right"), src_bytes))
            m_fld = re.search(r"(?:\.|->)\s*(child_frame_id|frame_id)$", left.strip())
            if m_fld and right is not None:
                check_frame(right, node.start_point[0] + 1, f"`.{m_fld.group(1)}`")

        # 2) Quaternion declarations: Eigen::Quaterniond q(x, y, z, w); OR q{x, y, z, w};
        elif node.type == "declaration":
            type_txt = _node_text(node.child_by_field_name("type"), src_bytes)
            is_eigen = bool(re.search(r"\bEigen::Quaternion", type_txt))
            is_tf2 = bool(re.search(r"\btf2::Quaternion\b", type_txt))
            if is_eigen or is_tf2:
                for sub in node.children:
                    if sub.type == "init_declarator":
                        arg_holder = None
                        for ch in sub.children:
                            if ch.type in ("argument_list", "initializer_list"):
                                arg_holder = ch
                                break
                        if arg_holder is not None:
                            check_quat_args(is_eigen, _split_top_args(arg_holder, src_bytes), node.start_point[0] + 1)
                    elif sub.type == "function_declarator":
                        # C++ Most Vexing Parse in tree-sitter-cpp when ctor args are identifiers: `q(x, y, z, w);`
                        # Skip real typed function prototypes like `Eigen::Quaterniond from_xyzw(double q_x, ...);`
                        plist = None
                        for ch in sub.children:
                            if ch.type == "parameter_list":
                                plist = ch
                                break
                        if plist is not None:
                            has_typed_param = any(
                                gc.type == "primitive_type"
                                or gc.child_by_field_name("declarator") is not None
                                or any(ggc.type == "primitive_type" for ggc in gc.children)
                                for gc in plist.children
                                if gc.type == "parameter_declaration"
                            )
                            if not has_typed_param:
                                check_quat_args(is_eigen, _split_top_args(plist, src_bytes), node.start_point[0] + 1)

        # 3) Function / method calls: lookupTransform, sin/cos/tan/setRPY, asin/acos, temporary Quaternion(...)
        elif node.type == "call_expression":
            fn_txt = _node_text(node.child_by_field_name("function"), src_bytes).strip()
            fn_leaf = fn_txt.split("::")[-1].split("->")[-1].split(".")[-1]
            arg_list = None
            for ch in node.children:
                if ch.type == "argument_list":
                    arg_list = ch
                    break
            args = _split_top_args(arg_list, src_bytes)
            ln = node.start_point[0] + 1

            if re.search(r"\bEigen::Quaternion", fn_txt):
                check_quat_args(True, args, ln)
            elif re.search(r"\btf2::Quaternion\b", fn_txt):
                check_quat_args(False, args, ln)

            # CPG003 & CPG006: lookupTransform / canTransform
            if fn_leaf in ("lookupTransform", "canTransform") and len(args) >= 2:
                f_tgt = _strip_quotes(args[0])
                f_src = _strip_quotes(args[1])
                if f_tgt and f_src:
                    if f_tgt == f_src:
                        emit(
                            "CPG003",
                            Severity.MEDIUM,
                            Category.FRAME,
                            ln,
                            f"Self-transform lookup between identical frames (`{f_tgt}` -> `{f_src}`).",
                            "Check target_frame and source_frame arguments.",
                        )
                    check_frame(f_tgt, ln, "`lookupTransform` target")
                    check_frame(f_src, ln, "`lookupTransform` source")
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
                            ln,
                            f"Disconnected URDF kinematic path: `{f_tgt}` and `{f_src}` belong to separate joint components.",
                            "Connect target and source links in your URDF/Xacro joint hierarchy.",
                        )

            # CPG004: Check EACH argument independently so one converted arg does not mask unconverted peers (e.g. setRPY)
            elif fn_leaf in ("sin", "cos", "tan", "setRPY") and args:
                for arg_item in args:
                    if not _CONV_GUARD_RE.search(arg_item):
                        deg_match = _DEG_VAR_RE.search(arg_item)
                        if deg_match:
                            emit(
                                "CPG004",
                                Severity.CRITICAL,
                                Category.UNIT,
                                ln,
                                f"Degree variable `{deg_match.group(1)}` passed to radian function `{fn_leaf}(...)` without conversion.",
                                f"Convert via `angles::from_degrees({deg_match.group(1)})` or `* M_PI / 180.0`.",
                            )
                            break

            # CPG005: Unclamped asin/acos in quaternion/euler math (respects std::clamp AND enclosing `if (abs(sinp) >= 1)`)
            elif fn_leaf in ("asin", "acos") and args:
                arg_clean = args[0]
                if _CLAMP_CALL_RE.search(arg_clean):
                    continue
                # Check enclosing `if_statement` domain guard anywhere up to function root
                guarded_by_if = False
                enclosing_fn: Optional[Node] = node.parent
                cur = node.parent
                while cur is not None:
                    if cur.type == "if_statement":
                        cond_t = _node_text(cur.child_by_field_name("condition"), src_bytes)
                        if any(k in cond_t for k in ("abs(", "fabs(", ">= 1", "> 1", "<= -1", "< -1")):
                            guarded_by_if = True
                            break
                    if cur.type == "function_definition":
                        enclosing_fn = cur
                        break
                    cur = cur.parent
                if guarded_by_if:
                    continue

                nearby = "\n".join(raw_lines[max(0, ln - 8) : ln])
                has_local_clamp = bool(
                    re.search(rf"\b{re.escape(arg_clean)}\s*=\s*(?:std::)?(?:clamp|clip|min|max|fmin|fmax)\b", nearby)
                    or re.search(rf"(?:std::)?(?:clamp|clip|min|max|fmin|fmax)\s*\([^;]*\b{re.escape(arg_clean)}\b", nearby)
                )
                if has_local_clamp:
                    continue

                arg_l = arg_clean.lower()
                fn_ctx = _node_text(enclosing_fn, src_bytes).lower() if enclosing_fn else ""
                is_quat_ctx = (
                    any(k in arg_l for k in ("sinp", "cosp", "quat", ".w", ".x", ".y", ".z"))
                    or ("sinp" in fn_ctx or "cosp" in fn_ctx or "quaternion" in fn_ctx or "euler" in fn_ctx)
                )
                if is_quat_ctx:
                    emit(
                        "CPG005",
                        Severity.HIGH,
                        Category.QUATERNION,
                        ln,
                        f"Unclamped `{fn_leaf}({arg_clean})` in quaternion/Euler math can yield NaN on floating-point overshoot beyond [-1, 1].",
                        f"Clamp input via `std::clamp({arg_clean}, -1.0, 1.0)` before calling `{fn_leaf}`.",
                    )

    return findings
