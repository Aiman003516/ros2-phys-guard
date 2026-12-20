"""Python AST checker for ROS 2 coordinate frames, quaternions, and physical units."""

from __future__ import annotations

import ast
import difflib
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from ros2_phys_guard.kinematic_graph import KinematicGraph
from ros2_phys_guard.models import Category, Finding, Severity, URDFInfo
from ros2_phys_guard.smt_prover import check_python_smt
from ros2_phys_guard.urdf_parser import STANDARD_ROS_FRAMES

_RAD_TRIG_FUNCS = frozenset({"sin", "cos", "tan"})
_ARC_DOMAIN_FUNCS = frozenset({"asin", "arcsin", "acos", "arccos"})
_CLAMP_FUNCS = frozenset({"clip", "clamp", "min", "max"})
_QUAT_EULER_FUNCS = frozenset({"quaternion_from_euler", "from_euler"})
_DEG_TO_RAD_FUNCS = frozenset({"radians", "deg2rad"})
_RAD_TO_DEG_FUNCS = frozenset({"degrees", "rad2deg"})

_WXYZ_APIS = frozenset({"transforms3d", "pyquaternion", "mujoco"})
_XYZW_APIS = frozenset({"tf_transformations", "scipy"})

_UNIT_GROUPS: Dict[str, str] = {
    "deg": "angle",
    "degrees": "angle",
    "rad": "angle",
    "radians": "angle",
    "mm": "length",
    "cm": "length",
    "m": "length",
    "meters": "length",
    "km": "length",
}


def _call_name(node: ast.Call) -> str:
    """Return dotted or simple callable name."""
    func = node.func
    parts: List[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return ".".join(reversed(parts))


def _attr_chain(node: ast.AST) -> List[str]:
    """Extract dotted attribute chain ['msg', 'header', 'frame_id'] if applicable."""
    parts: List[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    else:
        return []
    return list(reversed(parts))


def _is_quat_component(tok: str, axis: str) -> bool:
    """Match axis token (`x`, `qx`, `q_x`, `quat_x`) without triggering on `max`, `idx`, `yaw`, `raw`, `new`."""
    t = tok.lower().strip()
    return t in (axis, f"q{axis}") or t.endswith(f"_{axis}")


def _unit_of_name(name: str) -> Optional[str]:
    """Infer explicit physical unit suffix from a variable or attribute identifier."""
    lower = name.lower()
    for suffix in ("degrees", "radians", "meters", "deg", "rad", "mm", "cm", "km", "m"):
        if lower.endswith("_" + suffix):
            return suffix
    return None


def _num_val(node: ast.AST) -> Optional[float]:
    """Evaluate signed numeric constant if simple."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _num_val(node.operand)
        return -v if v is not None else None
    return None


_DEG_TO_RAD_EXPR_RE = re.compile(
    r"(?:\*\s*\(?\s*(?:math\.pi|np\.pi|pi)\s*/\s*180(?:\.0)?\s*\)?|\(?\s*(?:math\.pi|np\.pi|pi)\s*/\s*180(?:\.0)?\s*\)?\s*\*|/\s*180(?:\.0)?\s*\*\s*(?:math\.pi|np\.pi|pi)\b|\*\s*0\.01745|0\.01745\d*\s*\*)"
)
_TO_METERS_EXPR_RE = re.compile(
    r"(?:\*\s*(?:0\.001|0\.01|1e-3|1e-2|1e-03|1e-02|10\s*\*\*\s*\(?-[23]\)?)\b|(?:0\.001|0\.01|1e-3|1e-2|1e-03|1e-02|10\s*\*\*\s*\(?-[23]\)?)\s*\*|/\s*(?:100|1000)(?:\.0)?\b)"
)


def _is_valid_deg_to_rad(node: ast.AST, func_names: frozenset[str]) -> bool:
    """Check if an AST expression converts degrees -> radians (never accepting `* 180 / pi` or `* 2 * pi`)."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if _call_name(sub).split(".")[-1] in func_names:
                return True
    norm_txt = " ".join(ast.unparse(node).split())
    return bool(_DEG_TO_RAD_EXPR_RE.search(norm_txt))


def _is_valid_to_meters(node: ast.AST) -> bool:
    """Check if an AST expression down-scales mm/cm to meters (`* 0.001`, `/ 1000`, `* 0.01`, `/ 100`)."""
    norm_txt = " ".join(ast.unparse(node).split())
    return bool(_TO_METERS_EXPR_RE.search(norm_txt))


class _PythonPhysVisitor(ast.NodeVisitor):
    """AST visitor collecting physical-semantics findings in a Python ROS 2 module."""

    def __init__(self, file_path: str, source_lines: List[str], urdf: URDFInfo, root: Optional[Path] = None) -> None:
        self.file_path = file_path
        self.root = root
        self.lines = source_lines
        self.urdf = urdf
        self.findings: List[Finding] = []
        self.wxyz_imports: Set[str] = set()
        self.xyzw_imports: Set[str] = set()
        self.has_geometry_quat = False
        self._clamped_vars: Set[str] = set()
        self._in_quat_euler_func = False
        self._seen_keys: Set[Tuple[str, int, str]] = set()
        self.allowed_frames = urdf.links | STANDARD_ROS_FRAMES
        self.kinematic_graph = KinematicGraph(urdf) if (urdf.has_urdf and urdf.joints) else None

    def _line_snippet(self, lineno: int) -> str:
        if 1 <= lineno <= len(self.lines):
            return self.lines[lineno - 1].strip()
        return ""

    def _emit(
        self,
        rule_id: str,
        severity: Severity,
        category: Category,
        lineno: int,
        message: str,
        suggestion: str,
    ) -> None:
        key = (rule_id, lineno, message)
        if key in self._seen_keys:
            return
        self._seen_keys.add(key)
        self.findings.append(
            Finding(
                rule_id=rule_id,
                severity=severity,
                category=category,
                file_path=self.file_path,
                line=lineno,
                message=message,
                suggestion=suggestion,
                snippet=self._line_snippet(lineno),
            )
        )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root in _WXYZ_APIS:
                self.wxyz_imports.add(root)
            if root in _XYZW_APIS:
                self.xyzw_imports.add(root)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = (node.module or "").split(".")[0]
        if mod in _WXYZ_APIS:
            self.wxyz_imports.add(mod)
        if mod in _XYZW_APIS:
            self.xyzw_imports.add(mod)
        if node.module and "geometry_msgs" in node.module:
            for alias in node.names:
                if alias.name == "Quaternion":
                    self.has_geometry_quat = True
                    self.xyzw_imports.add("geometry_msgs.Quaternion")
        self.generic_visit(node)

    def _visit_func_common(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._check_partial_orientation_writes(node)  # type: ignore[arg-type]
        prev_clamped = self._clamped_vars
        prev_quat_ctx = self._in_quat_euler_func
        self._clamped_vars = set()
        fname_l = node.name.lower()
        self._in_quat_euler_func = any(k in fname_l for k in ("quat", "euler", "eular", "rpy"))
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign):
                if any(
                    isinstance(c, ast.Call) and _call_name(c).split(".")[-1].lower() in _CLAMP_FUNCS
                    for c in ast.walk(sub.value)
                ):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            self._clamped_vars.add(tgt.id)
        self.generic_visit(node)
        self._clamped_vars = prev_clamped
        self._in_quat_euler_func = prev_quat_ctx

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func_common(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func_common(node)

    def visit_If(self, node: ast.If) -> None:
        # Recognize both `if abs(sinp) >= 1: ... else: asin(sinp)` AND positive `if abs(sinp) < 1: asin(sinp)` guards
        test_src = ast.unparse(node.test).lower()
        guarded_name: Optional[str] = None
        is_positive_in_range = False
        if any(k in test_src for k in ("abs(", "fabs(", ">= 1", "> 1", "<= -1", "< -1", "<= 1", "< 1", ">= -1", "> -1")):
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Name) and sub.id.lower() in ("sinp", "cosp", "val", "pitch_sin"):
                    guarded_name = sub.id
                    break
            if guarded_name and (
                re.search(r"(?:<|<=)\s*1(?:\.0)?\b", test_src) and not re.search(r"(?:>=|>)\s*1(?:\.0)?\b", test_src)
            ):
                is_positive_in_range = True
        self.visit(node.test)
        prev = set(self._clamped_vars)
        if guarded_name and is_positive_in_range:
            self._clamped_vars.add(guarded_name)
        for s in node.body:
            self.visit(s)
        self._clamped_vars = set(prev)
        if guarded_name and node.orelse and not is_positive_in_range:
            self._clamped_vars.add(guarded_name)
        for s in node.orelse:
            self.visit(s)
        self._clamped_vars = prev

    def _check_partial_orientation_writes(self, func_node: ast.FunctionDef) -> None:
        """Detect setting orientation.{x,y,z} on a ROS msg without setting .w or normalizing."""
        writes: Dict[str, Tuple[Set[str], int]] = {}
        has_norm_call = False
        for sub in ast.walk(func_node):
            if isinstance(sub, ast.Call) and "norm" in _call_name(sub).lower():
                has_norm_call = True
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    chain = _attr_chain(tgt)
                    if len(chain) >= 2 and chain[-1] in ("x", "y", "z", "w") and chain[-2] in ("orientation", "rotation"):
                        base = ".".join(chain[:-1])
                        attrs, first_line = writes.get(base, (set(), sub.lineno))
                        attrs.add(chain[-1])
                        writes[base] = (attrs, min(first_line, sub.lineno))
        for base, (attrs, lineno) in writes.items():
            if attrs.issubset({"x", "y", "z"}) and len(attrs) >= 2 and not has_norm_call:
                self._emit(
                    "PG002",
                    Severity.HIGH,
                    Category.QUATERNION,
                    lineno,
                    f"Setting `{base}` components ({', '.join(sorted(attrs))}) without setting `.w` or normalizing (ROS defaults w=1.0, producing |q| != 1).",
                    f"Explicitly compute `{base}.w` and normalize the quaternion so x^2+y^2+z^2+w^2 == 1.0.",
                )

    def _check_frame_literal(self, frame: str, lineno: int, context: str) -> None:
        clean = frame.lstrip("/")
        p_obj = Path(self.file_path)
        if self.root is not None:
            try:
                dir_parts = {p.lower() for p in p_obj.relative_to(self.root).parts[:-1]}
            except ValueError:
                dir_parts = {p_obj.parent.name.lower()}
        else:
            dir_parts = {p_obj.parent.name.lower()}
        is_test = bool(dir_parts & {"test", "tests", "testing"}) or p_obj.stem.lower().startswith(("test_", "integration_test_"))
        if not clean or not self.urdf.has_urdf or len(self.urdf.links) < 2 or is_test:
            return
        if clean not in self.allowed_frames:
            matches = difflib.get_close_matches(clean, sorted(self.allowed_frames), n=1, cutoff=0.6)
            hint = f" Did you mean `{matches[0]}`?" if matches else ""
            self._emit(
                "PG003",
                Severity.HIGH,
                Category.FRAME,
                lineno,
                f"Coordinate frame `{frame}` used in {context} was not found in repository URDF/Xacro links.{hint}",
                "Verify the frame name against your URDF `<link name=...>` definitions or add standard parent links.",
            )

    def visit_Assign(self, node: ast.Assign) -> None:
        for tgt in node.targets:
            chain = _attr_chain(tgt)
            if chain and chain[-1] in ("frame_id", "child_frame_id"):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    self._check_frame_literal(node.value.value, node.lineno, f"`.{chain[-1]}`")

            # Check non-meter units assigned to REP-103 ROS position/translation fields
            if len(chain) >= 2 and chain[-1] in ("x", "y", "z") and chain[-2] in ("position", "translation"):
                self._check_position_units(node.value, ".".join(chain), node.lineno)
            if len(chain) >= 2 and chain[-1] in ("x", "y", "z") and chain[-2] == "angular":
                self._check_angular_units(node.value, ".".join(chain), node.lineno)

        self.generic_visit(node)

    def _check_position_units(self, value_node: ast.AST, target_name: str, lineno: int) -> None:
        """Flag _mm/_cm variables assigned directly to ROS position/translation without scaling."""
        if _is_valid_to_meters(value_node):
            return
        for sub in ast.walk(value_node):
            if isinstance(sub, ast.Name):
                u = _unit_of_name(sub.id)
                if u in ("mm", "cm"):
                    self._emit(
                        "PG004",
                        Severity.HIGH,
                        Category.UNIT,
                        lineno,
                        f"Variable `{sub.id}` (unit `{u}`) assigned directly to `{target_name}` without meters conversion (ROS REP-103 mandates meters).",
                        f"Convert `{sub.id}` to meters (e.g., `* 1e-3` for mm or `* 1e-2` for cm).",
                    )
                    return

    def _check_angular_units(self, value_node: ast.AST, target_name: str, lineno: int) -> None:
        if _is_valid_deg_to_rad(value_node, _DEG_TO_RAD_FUNCS):
            return
        for sub in ast.walk(value_node):
            if isinstance(sub, ast.Name):
                u = _unit_of_name(sub.id)
                if u in ("deg", "degrees"):
                    self._emit(
                        "PG004",
                        Severity.HIGH,
                        Category.UNIT,
                        lineno,
                        f"Variable `{sub.id}` (degrees) assigned directly to `{target_name}` without radian conversion (ROS REP-103 mandates rad/s).",
                        f"Wrap `{sub.id}` with `math.radians({sub.id})`.",
                    )
                    return

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, (ast.Add, ast.Sub)):
            left_unit = self._infer_expr_unit(node.left)
            right_unit = self._infer_expr_unit(node.right)
            if left_unit and right_unit and left_unit != right_unit:
                if _UNIT_GROUPS.get(left_unit) == _UNIT_GROUPS.get(right_unit):
                    self._emit(
                        "PG004",
                        Severity.HIGH,
                        Category.UNIT,
                        node.lineno,
                        f"Incompatible physical units combined (`{left_unit}` vs `{right_unit}`).",
                        "Convert both operands to canonical SI units (`m`, `rad`) before arithmetic.",
                    )
        self.generic_visit(node)

    def _infer_expr_unit(self, node: ast.AST) -> Optional[str]:
        if isinstance(node, ast.Name):
            return _unit_of_name(node.id)
        if isinstance(node, ast.Attribute):
            return _unit_of_name(node.attr)
        return None

    def visit_Call(self, node: ast.Call) -> None:
        full_name = _call_name(node)
        short_name = full_name.split(".")[-1]

        # 1) Quaternion constructor order / normalization checks
        if short_name == "Quaternion" or full_name.endswith("from_quat"):
            self._check_quaternion_call(node, full_name, short_name)

        # 2) WXYZ vs XYZW cross-library misuse
        if full_name.startswith(("transforms3d.quaternions.", "t3d.quaternions.", "quaternions.")) or short_name in (
            "quat2mat",
            "quat2euler",
            "qmult",
            "qconjugate",
        ):
            self._check_wxyz_call_args(node, full_name)

        # 3) tf2 lookup_transform / can_transform checks
        if short_name in ("lookup_transform", "can_transform") and len(node.args) >= 2:
            self._check_tf_lookup(node)

        # 4) Angle unit checks in trig & euler calls
        if short_name in _RAD_TRIG_FUNCS and node.args:
            self._check_rad_arg(node.args[0], full_name, node.lineno)
        if short_name in _QUAT_EULER_FUNCS:
            has_degrees_true = any(
                kw.arg == "degrees" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            )
            if not has_degrees_true:
                for arg in node.args:
                    self._check_rad_arg(arg, full_name, node.lineno)

        # 5) Double conversion check: math.radians(x_rad)
        if short_name in _DEG_TO_RAD_FUNCS and node.args:
            u = self._infer_expr_unit(node.args[0])
            if u in ("rad", "radians"):
                self._emit(
                    "PG004",
                    Severity.HIGH,
                    Category.UNIT,
                    node.lineno,
                    f"Variable `{ast.unparse(node.args[0])}` appears already in radians (`_{u}`) but is passed to `{full_name}`.",
                    "Remove the redundant radian conversion.",
                )

        # 6) Unclamped asin/acos in quaternion-to-euler or quaternion expressions (NaN / ValueError at gimbal lock)
        if short_name in _ARC_DOMAIN_FUNCS and node.args:
            self._check_unclamped_arc(node.args[0], full_name, node.lineno)

        self.generic_visit(node)

    def _check_unclamped_arc(self, arg: ast.AST, full_name: str, lineno: int) -> None:
        has_inline_clamp = any(
            isinstance(sub, ast.Call) and _call_name(sub).split(".")[-1].lower() in _CLAMP_FUNCS
            for sub in ast.walk(arg)
        )
        if has_inline_clamp:
            return
        arg_var = arg.id if isinstance(arg, ast.Name) else None
        if arg_var and arg_var in self._clamped_vars:
            return
        expr_text = ast.unparse(arg).lower()
        looks_quat_expr = self._in_quat_euler_func or any(
            tok in expr_text for tok in ("sinp", "cosp", ".w", ".x", ".y", ".z")
        )
        if looks_quat_expr:
            self._emit(
                "PG005",
                Severity.HIGH,
                Category.QUATERNION,
                lineno,
                f"Unclamped `{full_name}({ast.unparse(arg)})` in quaternion/Euler conversion can return NaN or raise ValueError if float precision exceeds [-1, 1].",
                f"Clamp input to [-1.0, 1.0] first (e.g., `np.clip({ast.unparse(arg)}, -1.0, 1.0)` or `max(-1.0, min(1.0, ...))`).",
            )

    def _check_tf_lookup(self, node: ast.Call) -> None:
        a0, a1 = node.args[0], node.args[1]
        if isinstance(a0, ast.Constant) and isinstance(a1, ast.Constant) and isinstance(a0.value, str) and isinstance(a1.value, str):
            if a0.value == a1.value:
                self._emit(
                    "PG003",
                    Severity.MEDIUM,
                    Category.FRAME,
                    node.lineno,
                    f"Redundant/self transform lookup between identical frames (`{a0.value}` -> `{a1.value}`).",
                    "Ensure target_frame and source_frame refer to distinct frames in the tf2 tree.",
                )
            self._check_frame_literal(a0.value, node.lineno, "`lookup_transform` target")
            self._check_frame_literal(a1.value, node.lineno, "`lookup_transform` source")
            if (
                self.kinematic_graph is not None
                and a0.value != a1.value
                and a0.value.lstrip("/") in self.urdf.links
                and a1.value.lstrip("/") in self.urdf.links
                and not self.kinematic_graph.are_connected(a0.value, a1.value)
            ):
                self._emit(
                    "PG006",
                    Severity.CRITICAL,
                    Category.KINEMATIC_GRAPH,
                    node.lineno,
                    f"Disconnected URDF kinematic path: `{a0.value}` and `{a1.value}` belong to separate joint components.",
                    "Ensure a `<joint>` chain connects target and source links in your URDF/Xacro.",
                )
        elif isinstance(a0, ast.Name) and isinstance(a1, ast.Name) and a0.id == a1.id:
            self._emit(
                "PG003",
                Severity.MEDIUM,
                Category.FRAME,
                node.lineno,
                f"Identical frame variables passed to tf2 (`{a0.id}`, `{a1.id}`).",
                "Verify source vs target frame variable names.",
            )

    def _check_rad_arg(self, arg: ast.AST, full_name: str, lineno: int) -> None:
        if _is_valid_deg_to_rad(arg, _DEG_TO_RAD_FUNCS):
            return
        for sub in ast.walk(arg):
            if isinstance(sub, ast.Name):
                u = _unit_of_name(sub.id)
                if u in ("deg", "degrees"):
                    self._emit(
                        "PG004",
                        Severity.CRITICAL,
                        Category.UNIT,
                        lineno,
                        f"Variable `{sub.id}` (degrees) passed directly to radian function `{full_name}` without conversion.",
                        f"Convert to radians first via `math.radians({sub.id})` or `np.deg2rad({sub.id})` (or pass `degrees=True` if supported).",
                    )
                    return

    def _check_wxyz_call_args(self, node: ast.Call, full_name: str) -> None:
        """Detect passing an [x, y, z, w] list/tuple into a [w, x, y, z] API like transforms3d."""
        for arg in node.args[:2]:
            if isinstance(arg, (ast.List, ast.Tuple)) and len(arg.elts) == 4:
                names = []
                for el in arg.elts:
                    if isinstance(el, ast.Attribute):
                        names.append(el.attr.lower())
                    elif isinstance(el, ast.Name):
                        names.append(el.id.lower())
                if len(names) == 4 and (
                    (_is_quat_component(names[0], "x") and _is_quat_component(names[3], "w"))
                    or names == ["x", "y", "z", "w"]
                    or names == ["qx", "qy", "qz", "qw"]
                ):
                    self._emit(
                        "PG001",
                        Severity.CRITICAL,
                        Category.QUATERNION,
                        node.lineno,
                        f"Quaternion in `[x, y, z, w]` order passed to `{full_name}` which strictly expects `[w, x, y, z]` order.",
                        "Reorder components to `[w, x, y, z]` when calling `transforms3d` / `pyquaternion` / `mujoco`.",
                    )

    def _check_quaternion_call(self, node: ast.Call, full_name: str, short_name: str) -> None:
        # Check [w, x, y, z] passed into scipy Rotation.from_quat (respect scalar_first=True!)
        has_scalar_first_true = any(
            kw.arg == "scalar_first" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in node.keywords
        )
        if not has_scalar_first_true and full_name.endswith("from_quat") and node.args and isinstance(node.args[0], (ast.List, ast.Tuple)):
            elts = node.args[0].elts
            if len(elts) == 4:
                names = []
                for el in elts:
                    if isinstance(el, ast.Attribute):
                        names.append(el.attr.lower())
                    elif isinstance(el, ast.Name):
                        names.append(el.id.lower())
                if len(names) == 4 and (
                    (_is_quat_component(names[0], "w") and _is_quat_component(names[3], "z"))
                    or names == ["w", "x", "y", "z"]
                    or names == ["qw", "qx", "qy", "qz"]
                ):
                    self._emit(
                        "PG001",
                        Severity.CRITICAL,
                        Category.QUATERNION,
                        node.lineno,
                        f"Quaternion in `[w, x, y, z]` order passed to `{full_name}` which strictly expects `[x, y, z, w]` order.",
                        "Pass `[x, y, z, w]` to `Rotation.from_quat` (or set `scalar_first=True` in SciPy >= 1.14).",
                    )
                    return

        # Check mixing pyquaternion / transforms3d with geometry_msgs Quaternion in same file
        if short_name == "Quaternion" and self.wxyz_imports and self.has_geometry_quat and len(node.args) == 4 and not node.keywords:
            self._emit(
                "PG001",
                Severity.HIGH,
                Category.QUATERNION,
                node.lineno,
                "Positional `Quaternion(a, b, c, d)` call in a file importing both `[w,x,y,z]` and `[x,y,z,w]` quaternion libraries.",
                "Use explicit keyword arguments (`Quaternion(x=..., y=..., z=..., w=...)` or `Quaternion(w=..., x=..., y=..., z=...)`) to prevent silent axis inversion.",
            )

        # Check numeric literal norm != 1.0
        vals: Optional[List[float]] = None
        if len(node.args) == 4:
            cand = [_num_val(a) for a in node.args]
            if all(v is not None for v in cand):
                vals = [float(v) for v in cand if v is not None]
        elif short_name == "Quaternion" and node.keywords:
            kw_map = {kw.arg: _num_val(kw.value) for kw in node.keywords if kw.arg in ("x", "y", "z", "w")}
            if kw_map and all(v is not None for v in kw_map.values()):
                # Default ROS Quaternion has w=1.0, x=y=z=0.0
                vals = [
                    float(kw_map.get("x") or 0.0),
                    float(kw_map.get("y") or 0.0),
                    float(kw_map.get("z") or 0.0),
                    float(kw_map.get("w") if "w" in kw_map else 1.0),
                ]
        elif full_name.endswith("from_quat") and node.args and isinstance(node.args[0], (ast.List, ast.Tuple)) and len(node.args[0].elts) == 4:
            cand = [_num_val(e) for e in node.args[0].elts]
            if all(v is not None for v in cand):
                vals = [float(v) for v in cand if v is not None]

        if vals is not None:
            norm = math.sqrt(sum(v * v for v in vals))
            if norm < 1e-9 or abs(norm - 1.0) > 1e-3:
                self._emit(
                    "PG002",
                    Severity.CRITICAL if norm < 1e-9 else Severity.HIGH,
                    Category.QUATERNION,
                    node.lineno,
                    f"Quaternion literal {vals} is not unit-length (||q|| = {norm:.4f}).",
                    "Normalize the quaternion components so ||q|| == 1.0 (zero/unnormalized quaternions corrupt tf2 rotations).",
                )


def check_python_file(path: Path, urdf: URDFInfo, root: Optional[Path] = None) -> List[Finding]:
    """Run deterministic AST physical-semantics checks on a single Python file."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError:
        return []
    lines = text.splitlines()
    visitor = _PythonPhysVisitor(str(path), lines, urdf, root=root)
    visitor.visit(tree)
    findings = visitor.findings
    findings.extend(check_python_smt(tree, str(path), lines))
    return findings
