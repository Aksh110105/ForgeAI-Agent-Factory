"""Safe AST-based mathematical expression evaluator tool."""

from __future__ import annotations

import ast
import operator
import re
from typing import Any, Callable, Dict

_BINARY_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large for safe calculation.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_eval_node(arg) for arg in node.args]
        if node.func.id == "round" and len(args) == 2:
            return float(round(args[0], int(args[1])))
        return float(fn(*args))
    raise ValueError(f"Unsupported or unsafe expression element: {type(node).__name__}")


def calculate(expr: str) -> Dict[str, Any]:
    """Safely evaluate an arithmetic expression without using Python's eval()."""
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr.strip())
    if not cleaned:
        raise ValueError("Empty expression.")
    if len(cleaned) > 200:
        raise ValueError("Expression exceeds maximum safe length.")
    tree = ast.parse(cleaned, mode="eval")
    value = _eval_node(tree)
    # Present integers cleanly when exact
    formatted: int | float = int(value) if value.is_integer() else round(value, 4)
    return {"expression": cleaned, "result": formatted}
