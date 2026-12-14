"""Z3 SMT symbolic prover with path-sensitive SSA branch merging for ROS 2 control loops."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
        if fn in _MIN_SAFE_FUNCS and len(node.args) == 2:
            a = _to_z3_expr(node.args[0], vars_map, extra_constraints)
            b = _to_z3_expr(node.args[1], vars_map, extra_constraints)
            if a is not None and b is not None:
                return z3.If(a <= b, a, b)
        if fn in ("abs", "fabs") and len(node.args) == 1:
            a = _to_z3_expr(node.args[0], vars_map, extra_constraints)
            if a is not None:
                return z3.If(a >= 0, a, -a)
    return None


def _to_z3_cmp(
    test: ast.AST,
    vars_map: Dict[str, z3.ArithRef],
    extra_constraints: List[z3.BoolRef],
) -> Optional[z3.BoolRef]:
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        lhs = _to_z3_expr(test.left, vars_map, extra_constraints)
        rhs = _to_z3_expr(test.comparators[0], vars_map, extra_constraints)
        if lhs is None or rhs is None:
            return None
        op = test.ops[0]
        if isinstance(op, ast.Lt):
            return lhs < rhs
        if isinstance(op, ast.LtE):
            return lhs <= rhs
        if isinstance(op, ast.Gt):
            return lhs > rhs
        if isinstance(op, ast.GtE):
            return lhs >= rhs
        if isinstance(op, ast.Eq):
            return lhs == rhs
        if isinstance(op, ast.NotEq):
            return lhs != rhs
    if isinstance(test, ast.Name):
        v = _to_z3_expr(test, vars_map, extra_constraints)
        return (v != 0) if v is not None else None
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = _to_z3_cmp(test.operand, vars_map, extra_constraints)
        return z3.Not(inner) if inner is not None else None
    if isinstance(test, ast.BoolOp):
        parts = [_to_z3_cmp(v, vars_map, extra_constraints) for v in test.values]
        valid = [p for p in parts if p is not None]
        if not valid:
            return None
        return z3.And(*valid) if isinstance(test.op, ast.And) else z3.Or(*valid)
    return None


def _branch_exits_early(stmts: List[ast.stmt]) -> bool:
    return any(isinstance(s, (ast.Return, ast.Raise, ast.Continue, ast.Break)) for s in stmts)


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
            if isinstance(stmt, ast.Try) and any(
                isinstance(h.type, ast.Name) and h.type.id in ("ZeroDivisionError", "ArithmeticError", "Exception")
                for h in stmt.handlers
            ):
                continue

            if isinstance(stmt, ast.Assert):
                c_assert = _to_z3_cmp(stmt.test, cur_vars, cur_constraints)
                if c_assert is not None:
                    cur_constraints.append(c_assert)
                continue

            self._check_node_divisions(stmt, cur_constraints, cur_vars)

            # Support both `dt = ...` and `dt: float = ...`
            assign_target: Optional[str] = None
            assign_val: Optional[ast.AST] = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                assign_target, assign_val = stmt.targets[0].id, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                assign_target, assign_val = stmt.target.id, stmt.value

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

            elif isinstance(stmt, ast.If):
                cond_z3 = _to_z3_cmp(stmt.test, cur_vars, cur_constraints)
                then_constraints = list(cur_constraints)
                else_constraints = list(cur_constraints)
                if cond_z3 is not None:
                    then_constraints.append(cond_z3)
                    else_constraints.append(z3.Not(cond_z3))

                then_base_len = len(then_constraints)
                else_base_len = len(else_constraints)
                then_out_c, then_vars = self._walk_block(stmt.body, then_constraints, cur_vars)
                else_out_c, else_vars = self._walk_block(stmt.orelse, else_constraints, cur_vars)

                then_exits = _branch_exits_early(stmt.body)
                else_exits = _branch_exits_early(stmt.orelse)

                if then_exits and not else_exits:
                    if cond_z3 is not None:
                        cur_constraints.append(z3.Not(cond_z3))
                    cur_vars = else_vars
                    cur_constraints.extend(else_out_c[else_base_len:])
                elif else_exits and not then_exits:
                    if cond_z3 is not None:
                        cur_constraints.append(cond_z3)
                    cur_vars = then_vars
                    cur_constraints.extend(then_out_c[then_base_len:])
                elif not then_exits and not else_exits:
                    changed_keys = {
                        k
                        for k in (set(then_vars) | set(else_vars))
                        if then_vars.get(k) is not cur_vars.get(k) or else_vars.get(k) is not cur_vars.get(k)
                    }
                    if cond_z3 is not None:
                        for c in then_out_c[then_base_len:]:
                            cur_constraints.append(z3.Implies(cond_z3, c))
                        for c in else_out_c[else_base_len:]:
                            cur_constraints.append(z3.Implies(z3.Not(cond_z3), c))
                        for k in sorted(changed_keys):
                            t_v = then_vars.get(k, cur_vars.get(k))
                            e_v = else_vars.get(k, cur_vars.get(k))
                            if t_v is not None and e_v is not None:
                                merged = self._fresh_var(k)
                                cur_vars[k] = merged
                                self.env_defs[k.lower()] = merged
                                cur_constraints.append(merged == z3.If(cond_z3, t_v, e_v))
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
        if isinstance(node, ast.If):
            self._check_node_divisions(node.test, constraints, cur_vars)
            return
        if isinstance(node, ast.IfExp):
            self._check_node_divisions(node.test, constraints, cur_vars)
            cond_z3 = _to_z3_cmp(node.test, cur_vars, constraints)
            body_c = list(constraints) + ([cond_z3] if cond_z3 is not None else [])
            else_c = list(constraints) + ([z3.Not(cond_z3)] if cond_z3 is not None else [])
            self._check_node_divisions(node.body, body_c, cur_vars)
            self._check_node_divisions(node.orelse, else_c, cur_vars)
            return

        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            self._verify_divisor_nonzero(node, constraints, cur_vars)

        for child in ast.iter_child_nodes(node):
            self._check_node_divisions(child, constraints, cur_vars)

    def _verify_divisor_nonzero(
        self,
        node: ast.BinOp,
        constraints: List[z3.BoolRef],
        cur_vars: Dict[str, z3.ArithRef],
    ) -> None:
        div_name = node.right.id if isinstance(node.right, ast.Name) else ""
        rhs_z3 = _to_z3_expr(node.right, cur_vars, constraints)
        if rhs_z3 is None:
            return
        if div_name and not _is_critical_divisor(div_name, self.env_defs):
            return
        if not div_name:
            raw_txt = ast.unparse(node.right).lower()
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
            key = (node.lineno, ast.unparse(node.right))
            if key not in self._seen:
                self._seen.add(key)
                snippet = self.lines[node.lineno - 1].strip() if 1 <= node.lineno <= len(self.lines) else ""
                self.findings.append(
                    Finding(
                        rule_id="PG007",
                        severity=Severity.HIGH,
                        category=Category.CONTROL_SMT,
                        file_path=self.file_path,
                        line=node.lineno,
                        message=(
                            f"Z3 SMT proved division by zero is reachable for `{ast.unparse(node.right)}` "
                            f"(counterexample: {cex})."
                        ),
                        suggestion=(
                            f"Guard `{ast.unparse(node.right)}` before dividing "
                            f"(e.g., `if {ast.unparse(node.right)} <= 1e-6: return` or `max(..., 1e-6)`)."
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
