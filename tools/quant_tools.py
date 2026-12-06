"""Safe AST-validated numerical and metric verification tools for Quant auditing."""

from __future__ import annotations

import ast
import operator
import statistics
from typing import Any


_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent magnitude capped at 100 for safety.")
        return float(_SAFE_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def verify_metric_expression(expression: str, expected_value: float | None = None, tolerance: float = 1e-3) -> dict[str, Any]:
    """Safely evaluate an arithmetic research expression and check it against a claimed number.

    Args:
        expression: Arithmetic expression like '(84.2 - 79.1) / 79.1 * 100'.
        expected_value: Optional claimed value from a paper or draft to verify against.
        tolerance: Allowed absolute difference when checking expected_value.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        computed = _eval_ast(tree)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "expression": expression}

    result: dict[str, Any] = {
        "ok": True,
        "expression": expression,
        "computed": round(computed, 6),
    }
    if expected_value is not None:
        delta = abs(computed - expected_value)
        result["expected_value"] = expected_value
        result["abs_delta"] = round(delta, 6)
        result["matches_claim"] = delta <= tolerance
    return result


def summarize_numeric_series(values: list[float], label: str = "metric") -> dict[str, Any]:
    """Compute basic descriptive statistics (mean, median, stdev, min, max) on reported values."""
    if not values:
        return {"ok": False, "error": "Empty values list."}
    return {
        "ok": True,
        "label": label,
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": round(statistics.fmean(values), 6),
        "median": round(statistics.median(values), 6),
        "stdev": round(statistics.stdev(values), 6) if len(values) > 1 else 0.0,
    }
