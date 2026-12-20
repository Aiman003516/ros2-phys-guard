"""Z3 SMT symbolic prover with path-sensitive SSA branch merging for ROS 2 control loops."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import z3

from ros2_phys_guard.models import Category, Finding, Severity

_CRITICAL_DIVISOR_NAMES = frozenset(
    {
        "dt",
        "dt_sec",
        "delta_t",
        "time_step",
        "timestep",
        "period",
        "sample_time",
        "q_norm",
        "quat_norm",
        "norm",
        "magnitude",
        "wheel_radius",
        "wheel_base",
        "wheelbase",
        "mass",
    }
)

_MAX_SAFE_FUNCS = frozenset({"max", "fmax", "maximum"})
_MIN_SAFE_FUNCS = frozenset({"min", "fmin", "minimum"})


def _is_critical_divisor(name: str, env_defs: Dict[str, z3.ArithRef]) -> bool:
    low = name.lower()
    if low in _CRITICAL_DIVISOR_NAMES or low.startswith("dt_") or low.endswith("_dt"):
        return True
    return low in env_defs and any(t in low for t in ("dt", "delta", "norm", "step", "period"))


def _to_z3_expr(
    node: ast.AST,
    vars_map: Dict[str, z3.ArithRef],
    extra_constraints: List[z3.BoolRef],
) -> Optional[z3.ArithRef]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return z3.RealVal(float(node.value))

    if isinstance(node, ast.Name):
        if node.id not in vars_map:
            vars_map[node.id] = z3.Real(node.id)
        return vars_map[node.id]

    if isinstance(node, ast.UnaryOp):
        operand = _to_z3_expr(node.operand, vars_map, extra_constraints)
        if operand is None:
            return None
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        return None

    if isinstance(node, ast.BinOp):
        left = _to_z3_expr(node.left, vars_map, extra_constraints)
        right = _to_z3_expr(node.right, vars_map, extra_constraints)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        return None

    if isinstance(node, ast.Call):
        fn = node.func.attr.lower() if isinstance(node.func, ast.Attribute) else (
            node.func.id.lower() if isinstance(node.func, ast.Name) else ""
        )
        if fn in _MAX_SAFE_FUNCS and len(node.args) == 2:
            a = _to_z3_expr(node.args[0], vars_map, extra_constraints)
            b = _to_z3_expr(node.args[1], vars_map, extra_constraints)
            if a is not None and b is not None:
                return z3.If(a >= b, a, b)
            if a is None and b is not None:
                sym = z3.Real(f"__max_arg_{id(node.args[0])}")
                return z3.If(sym >= b, sym, b)
            if b is None and a is not None:
                sym = z3.Real(f"__max_arg_{id(node.args[1])}")
                return z3.If(a >= sym, a, sym)
        if fn in _MIN_SAFE_FUNCS and len(node.args) == 2:
            a = _to_z3_expr(node.args[0], vars_map, extra_constraints)
            b = _to_z3_expr(node.args[1], vars_map, extra_constraints)
            if a is not None and b is not None:
                return z3.If(a <= b, a, b)
            if a is None and b is not None:
                sym = z3.Real(f"__min_arg_{id(node.args[0])}")
                return z3.If(sym <= b, sym, b)
            if b is None and a is not None:
                sym = z3.Real(f"__min_arg_{id(node.args[1])}")
                return z3.If(a <= sym, a, sym)
        if fn in ("abs", "fabs") and len(node.args) == 1:
            a = _to_z3_expr(node.args[0], vars_map, extra_constraints)
            if a is not None:
                return z3.If(a >= 0, a, -a)
    return None


def _to_z3_branch_conds(
    test: ast.AST,
    vars_map: Dict[str, z3.ArithRef],
    extra_constraints: List[z3.BoolRef],
) -> Tuple[Optional[z3.BoolRef], Optional[z3.BoolRef]]:
    """Return `(then_cond, else_cond)` sound over-approximations (never dropping unmodeled `Or` or inverted `And`)."""
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        lhs = _to_z3_expr(test.left, vars_map, extra_constraints)
        rhs = _to_z3_expr(test.comparators[0], vars_map, extra_constraints)
        if lhs is None or rhs is None:
            return None, None
        op = test.ops[0]
        cond: Optional[z3.BoolRef] = None
        if isinstance(op, ast.Lt):
            cond = lhs < rhs
        elif isinstance(op, ast.LtE):
            cond = lhs <= rhs
        elif isinstance(op, ast.Gt):
            cond = lhs > rhs
        elif isinstance(op, ast.GtE):
            cond = lhs >= rhs
        elif isinstance(op, ast.Eq):
            cond = lhs == rhs
        elif isinstance(op, ast.NotEq):
            cond = lhs != rhs
        return (cond, z3.Not(cond)) if cond is not None else (None, None)

    if isinstance(test, ast.Name):
        v = _to_z3_expr(test, vars_map, extra_constraints)
        if v is None:
            return None, None
        cond = v != 0
        return cond, z3.Not(cond)

    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        t_c, e_c = _to_z3_branch_conds(test.operand, vars_map, extra_constraints)
        return e_c, t_c

    if isinstance(test, ast.BoolOp):
        subs = [_to_z3_branch_conds(v, vars_map, extra_constraints) for v in test.values]
        if isinstance(test.op, ast.And):
            then_parts = [t for t, _ in subs if t is not None]
            then_c = z3.And(*then_parts) if then_parts else None
            else_c = z3.Or(*(e for _, e in subs)) if all(e is not None for _, e in subs) else None
            return then_c, else_c
        then_c = z3.Or(*(t for t, _ in subs)) if all(t is not None for t, _ in subs) else None
        else_parts = [e for _, e in subs if e is not None]
        else_c = z3.And(*else_parts) if else_parts else None
        return then_c, else_c

    return None, None


def _to_z3_cmp(
    test: ast.AST,
    vars_map: Dict[str, z3.ArithRef],
    extra_constraints: List[z3.BoolRef],
) -> Optional[z3.BoolRef]:
    then_c, _ = _to_z3_branch_conds(test, vars_map, extra_constraints)
    return then_c


def _branch_exits_early(stmts: List[ast.stmt]) -> bool:
    return any(isinstance(s, (ast.Return, ast.Raise, ast.Continue, ast.Break)) for s in stmts)


def _extract_target_names(target: ast.AST, out: Set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _extract_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _extract_target_names(target.value, out)


def _collect_assigned_names(stmts: List[ast.stmt]) -> Set[str]:
    """Collect variable names reassigned anywhere inside a block (supports tuple/list unpacking)."""
    names: Set[str] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    _extract_target_names(tgt, names)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                _extract_target_names(node.target, names)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                _extract_target_names(node.target, names)
    return names


class _FuncSMTAnalyzer:
    """Symbolic path-sensitive analyzer using Z3 with proper SSA phi merging across branches."""

    def __init__(self, file_path: str, lines: List[str]) -> None:
        self.file_path = file_path
        self.lines = lines
        self.findings: List[Finding] = []
        self._seen: set[Tuple[int, str]] = set()
        self.vars_map: Dict[str, z3.ArithRef] = {}
        self.env_defs: Dict[str, z3.ArithRef] = {}
        self._ver_counter = 0

    def _fresh_var(self, name: str) -> z3.ArithRef:
        self._ver_counter += 1
        return z3.Real(f"{name}_v{self._ver_counter}")

    def analyze_function(self, func: ast.FunctionDef) -> List[Finding]:
        self._walk_block(func.body, [], self.vars_map)
        return self.findings

    def _walk_block(
        self,
        stmts: List[ast.stmt],
        constraints: List[z3.BoolRef],
        branch_vars: Dict[str, z3.ArithRef],
    ) -> Tuple[List[z3.BoolRef], Dict[str, z3.ArithRef]]:
        cur_constraints = list(constraints)
        cur_vars = dict(branch_vars)
        for stmt in stmts:
            if isinstance(stmt, ast.Try):
                catches_zero_div = any(
                    (
                        isinstance(h.type, ast.Name) and h.type.id in ("ZeroDivisionError", "ArithmeticError", "Exception")
                    )
                    or (
                        isinstance(h.type, ast.Tuple)
                        and any(
                            isinstance(e, ast.Name) and e.id in ("ZeroDivisionError", "ArithmeticError", "Exception")
                            for e in h.type.elts
                        )
                    )
                    or h.type is None
                    for h in stmt.handlers
                )
                if catches_zero_div:
                    saved_findings_len = len(self.findings)
                    try_c, try_out_vars = self._walk_block(stmt.body, cur_constraints, dict(cur_vars))
                    del self.findings[saved_findings_len:]
                else:
                    try_c, try_out_vars = self._walk_block(stmt.body, cur_constraints, dict(cur_vars))

                if stmt.orelse:
                    try_c, try_out_vars = self._walk_block(stmt.orelse, try_c, try_out_vars)

                mutated = _collect_assigned_names(stmt.body + stmt.orelse + [s for h in stmt.handlers for s in h.body])
                for h in stmt.handlers:
                    h_vars = dict(cur_vars)
                    for k in sorted(mutated):
                        ver = self._fresh_var(k)
                        h_vars[k] = ver
                        self.env_defs[k.lower()] = ver
                    self._walk_block(h.body, list(cur_constraints), h_vars)

                all_handlers_terminate = bool(stmt.handlers) and all(_branch_exits_early(h.body) for h in stmt.handlers)
                if not stmt.handlers or (not catches_zero_div and all_handlers_terminate):
                    cur_constraints, cur_vars = try_c, try_out_vars
                else:
                    for k in sorted(mutated):
                        ver = self._fresh_var(k)
                        cur_vars[k] = ver
                        self.env_defs[k.lower()] = ver

                if stmt.finalbody:
                    cur_constraints, cur_vars = self._walk_block(stmt.finalbody, cur_constraints, cur_vars)
                continue

            if isinstance(stmt, ast.Assert):
                c_assert = _to_z3_cmp(stmt.test, cur_vars, cur_constraints)
                if c_assert is not None:
                    cur_constraints.append(c_assert)
                continue

            self._check_node_divisions(stmt, cur_constraints, cur_vars)

            # Support `dt = ...`, `dt: float = ...`, `dt -= step`, and tuple unpacking `a, dt = ...`
            assign_target: Optional[str] = None
            assign_val: Optional[ast.AST] = None
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    assign_target, assign_val = stmt.targets[0].id, stmt.value
                elif (
                    len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], (ast.Tuple, ast.List))
                    and isinstance(stmt.value, (ast.Tuple, ast.List))
                    and len(stmt.targets[0].elts) == len(stmt.value.elts)
                    and not any(isinstance(e, ast.Starred) for e in stmt.targets[0].elts)
                ):
                    eval_pairs: List[Tuple[str, Optional[z3.ArithRef]]] = [
                        (
                            t_el.id if isinstance(t_el, ast.Name) else "",
                            _to_z3_expr(v_el, cur_vars, cur_constraints),
                        )
                        for t_el, v_el in zip(stmt.targets[0].elts, stmt.value.elts)
                    ]
                    for t_el in stmt.targets[0].elts:
                        if not isinstance(t_el, ast.Name):
                            fallback: Set[str] = set()
                            _extract_target_names(t_el, fallback)
                            for k in sorted(fallback):
                                ver = self._fresh_var(k)
                                cur_vars[k] = ver
                                self.env_defs[k.lower()] = ver
                    for tname, rhs_expr in eval_pairs:
                        if not tname:
                            continue
                        ver = self._fresh_var(tname)
                        cur_vars[tname] = ver
                        self.env_defs[tname.lower()] = ver
                        if rhs_expr is not None:
                            cur_constraints.append(ver == rhs_expr)
                else:
                    unpacked: Set[str] = set()
                    for tgt in stmt.targets:
                        _extract_target_names(tgt, unpacked)
                    for k in sorted(unpacked):
                        ver = self._fresh_var(k)
                        cur_vars[k] = ver
                        self.env_defs[k.lower()] = ver
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                assign_target, assign_val = stmt.target.id, stmt.value
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                tname = stmt.target.id
                rhs = _to_z3_expr(stmt.value, cur_vars, cur_constraints)
                old_sym = cur_vars.get(tname)
                if old_sym is None:
                    old_sym = _to_z3_expr(stmt.target, cur_vars, cur_constraints)
                ver = self._fresh_var(tname)
                cur_vars[tname] = ver
                self.env_defs[tname.lower()] = ver
                if old_sym is not None and rhs is not None:
                    if isinstance(stmt.op, ast.Add):
                        cur_constraints.append(ver == old_sym + rhs)
                    elif isinstance(stmt.op, ast.Sub):
                        cur_constraints.append(ver == old_sym - rhs)
                    elif isinstance(stmt.op, ast.Mult):
                        cur_constraints.append(ver == old_sym * rhs)
                    elif isinstance(stmt.op, ast.Div):
                        cur_constraints.append(ver == old_sym / rhs)

            if assign_target is not None and assign_val is not None:
                rhs = _to_z3_expr(assign_val, cur_vars, cur_constraints)
                if rhs is not None:
                    ver = self._fresh_var(assign_target)
                    cur_vars[assign_target] = ver
                    self.env_defs[assign_target.lower()] = ver
                    cur_constraints.append(ver == rhs)
                elif assign_target in cur_vars:
                    ver = self._fresh_var(assign_target)
                    cur_vars[assign_target] = ver

            elif isinstance(stmt, (ast.While, ast.For, ast.AsyncFor)):
                mutated = _collect_assigned_names(stmt.body + stmt.orelse)
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    _extract_target_names(stmt.target, mutated)

                # Assigning fresh SSA symbols to mutated vars havocs them cleanly without destroying pre-loop aliases
                loop_constraints = list(cur_constraints)
                loop_vars = dict(cur_vars)
                for k in sorted(mutated):
                    ver = self._fresh_var(k)
                    loop_vars[k] = ver
                    self.env_defs[k.lower()] = ver

                if isinstance(stmt, ast.While):
                    self._check_node_divisions(stmt.test, loop_constraints, loop_vars)
                    cond_z3 = _to_z3_cmp(stmt.test, loop_vars, loop_constraints)
                    if cond_z3 is not None:
                        loop_constraints.append(cond_z3)
                else:
                    self._check_node_divisions(stmt.iter, cur_constraints, cur_vars)

                self._walk_block(stmt.body, loop_constraints, loop_vars)
                if stmt.orelse:
                    self._walk_block(stmt.orelse, list(cur_constraints), dict(loop_vars))

                # Post-loop: havoc variables that may have been updated across iterations
                for k in sorted(mutated):
                    ver = self._fresh_var(k)
                    cur_vars[k] = ver
                    self.env_defs[k.lower()] = ver

            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    self._check_node_divisions(item.context_expr, cur_constraints, cur_vars)
                cur_constraints, cur_vars = self._walk_block(stmt.body, cur_constraints, cur_vars)

            elif isinstance(stmt, ast.If):
                self._check_node_divisions(stmt.test, cur_constraints, cur_vars)
                then_cond, else_cond = _to_z3_branch_conds(stmt.test, cur_vars, cur_constraints)
                cond_z3 = then_cond
                then_constraints = list(cur_constraints)
                else_constraints = list(cur_constraints)
                if then_cond is not None:
                    then_constraints.append(then_cond)
                if else_cond is not None:
                    else_constraints.append(else_cond)

                then_base_len = len(then_constraints)
                else_base_len = len(else_constraints)
                then_out_c, then_vars = self._walk_block(stmt.body, then_constraints, cur_vars)
                else_out_c, else_vars = self._walk_block(stmt.orelse, else_constraints, cur_vars)

                then_exits = _branch_exits_early(stmt.body)
                else_exits = _branch_exits_early(stmt.orelse)

                if then_exits and not else_exits:
                    if else_cond is not None:
                        cur_constraints.append(else_cond)
                    cur_vars = else_vars
                    cur_constraints.extend(else_out_c[else_base_len:])
                elif else_exits and not then_exits:
                    if then_cond is not None:
                        cur_constraints.append(then_cond)
                    cur_vars = then_vars
                    cur_constraints.extend(then_out_c[then_base_len:])
                elif not then_exits and not else_exits:
                    changed_keys = {
                        k
                        for k in (set(then_vars) | set(else_vars))
                        if then_vars.get(k) is not cur_vars.get(k) or else_vars.get(k) is not cur_vars.get(k)
                    }
                    if then_cond is not None and else_cond is not None:
                        for c in then_out_c[then_base_len:]:
                            cur_constraints.append(z3.Implies(then_cond, c))
                        for c in else_out_c[else_base_len:]:
                            cur_constraints.append(z3.Implies(else_cond, c))
                        for k in sorted(changed_keys):
                            t_v = then_vars.get(k, cur_vars.get(k))
                            e_v = else_vars.get(k, cur_vars.get(k))
                            if t_v is not None and e_v is not None:
                                merged = self._fresh_var(k)
                                cur_vars[k] = merged
                                self.env_defs[k.lower()] = merged
                                cur_constraints.append(merged == z3.If(then_cond, t_v, e_v))
                    elif changed_keys:
                        # Unmodeled condition: havoc changed variables via fresh unguarded SSA symbols or phi Bool
                        branch_sym = z3.Bool(f"unmodeled_branch_{self._ver_counter}")
                        for c in then_out_c[then_base_len:]:
                            cur_constraints.append(z3.Implies(branch_sym, c))
                        for c in else_out_c[else_base_len:]:
                            cur_constraints.append(z3.Implies(z3.Not(branch_sym), c))
                        for k in sorted(changed_keys):
                            t_v = then_vars.get(k, cur_vars.get(k))
                            e_v = else_vars.get(k, cur_vars.get(k))
                            if t_v is not None and e_v is not None:
                                merged = self._fresh_var(k)
                                cur_vars[k] = merged
                                self.env_defs[k.lower()] = merged
                                cur_constraints.append(merged == z3.If(branch_sym, t_v, e_v))
                            else:
                                merged = self._fresh_var(k)
                                cur_vars[k] = merged
                                self.env_defs[k.lower()] = merged

        return cur_constraints, cur_vars

    def _check_node_divisions(
        self,
        node: ast.AST,
        constraints: List[z3.BoolRef],
        cur_vars: Dict[str, z3.ArithRef],
    ) -> None:
        if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.Try)):
            return
        if isinstance(node, ast.IfExp):
            self._check_node_divisions(node.test, constraints, cur_vars)
            then_c, else_c = _to_z3_branch_conds(node.test, cur_vars, constraints)
            body_c = list(constraints) + ([then_c] if then_c is not None else [])
            else_c_list = list(constraints) + ([else_c] if else_c is not None else [])
            self._check_node_divisions(node.body, body_c, cur_vars)
            self._check_node_divisions(node.orelse, else_c_list, cur_vars)
            return

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            self._verify_divisor_nonzero(node.lineno, node.right, constraints, cur_vars)
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Div):
            self._verify_divisor_nonzero(node.lineno, node.value, constraints, cur_vars)

        for child in ast.iter_child_nodes(node):
            self._check_node_divisions(child, constraints, cur_vars)

    def _verify_divisor_nonzero(
        self,
        lineno: int,
        divisor_node: ast.AST,
        constraints: List[z3.BoolRef],
        cur_vars: Dict[str, z3.ArithRef],
    ) -> None:
        div_name = divisor_node.id if isinstance(divisor_node, ast.Name) else ""
        rhs_z3 = _to_z3_expr(divisor_node, cur_vars, constraints)
        if rhs_z3 is None:
            return
        if div_name and not _is_critical_divisor(div_name, self.env_defs):
            return
        if not div_name:
            raw_txt = ast.unparse(divisor_node).lower()
            if not any(k in raw_txt for k in ("dt", "norm", "delta", "period")):
                return

        solver = z3.Solver()
        solver.set("timeout", 400)
        for c in constraints:
            solver.add(c)
        solver.add(rhs_z3 == 0)

        if solver.check() == z3.sat:
            model = solver.model()
            cex_parts = []
            for decl in model.decls():
                val = model[decl]
                cex_parts.append(f"{decl.name()}={val}")
                if len(cex_parts) >= 3:
                    break
            cex = ", ".join(cex_parts) or "divisor=0"
            key = (lineno, ast.unparse(divisor_node))
            if key not in self._seen:
                self._seen.add(key)
                snippet = self.lines[lineno - 1].strip() if 1 <= lineno <= len(self.lines) else ""
                self.findings.append(
                    Finding(
                        rule_id="PG007",
                        severity=Severity.HIGH,
                        category=Category.CONTROL_SMT,
                        file_path=self.file_path,
                        line=lineno,
                        message=(
                            f"Z3 SMT proved division by zero is reachable for `{ast.unparse(divisor_node)}` "
                            f"(counterexample: {cex})."
                        ),
                        suggestion=(
                            f"Guard `{ast.unparse(divisor_node)}` before dividing "
                            f"(e.g., `if {ast.unparse(divisor_node)} <= 1e-6: return` or `max(..., 1e-6)`)."
                        ),
                        snippet=snippet,
                    )
                )


def check_python_smt(tree: ast.AST, file_path: str, source_lines: List[str]) -> List[Finding]:
    """Run Z3 symbolic checks across all functions in a parsed Python AST."""
    findings: List[Finding] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            analyzer = _FuncSMTAnalyzer(file_path, source_lines)
            findings.extend(analyzer.analyze_function(node))  # type: ignore[arg-type]
    return findings
