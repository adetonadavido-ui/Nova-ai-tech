"""NOVA v1.8 deterministic mathematics and science verification."""
from __future__ import annotations
import ast
import math
import re
from fractions import Fraction

SCHEMA = "nova-scientific-verification-v1.8"
MAX_EXPR_LENGTH = 160
MAX_ABS_VALUE = 10**15
MAX_EXPONENT = 12
_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b, ast.Mod: lambda a, b: a % b,
}
_ALLOWED_UNARY = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}


def safe_evaluate(expression: str) -> Fraction:
    """Evaluate only numeric constants and allowlisted arithmetic AST nodes."""
    if not isinstance(expression, str) or not expression.strip() or len(expression) > MAX_EXPR_LENGTH:
        raise ValueError("Expression is empty or exceeds the size limit.")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError("Expression is not valid arithmetic.") from exc

    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError("Non-finite numbers are not allowed.")
            value = Fraction(str(node.value))
        elif isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (right.denominator != 1 or abs(right.numerator) > MAX_EXPONENT):
                raise ValueError("Exponent is outside the supported range.")
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("Division by zero.")
            value = _ALLOWED_BINOPS[type(node.op)](left, right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
            value = _ALLOWED_UNARY[type(node.op)](visit(node.operand))
        else:
            raise ValueError("Only numeric constants and basic arithmetic operators are allowed.")
        if abs(value) > MAX_ABS_VALUE:
            raise ValueError("Result exceeds the supported numeric range.")
        return value
    return visit(tree)


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def verify_arithmetic_claim(expression: str, claimed_result: str) -> dict:
    try:
        actual, claimed = safe_evaluate(expression), safe_evaluate(claimed_result)
    except ValueError as exc:
        return {"status": "not_verifiable", "reason": str(exc)}
    correct = actual == claimed
    return {"status": "verified" if correct else "mismatch", "expression": expression,
            "claimed_result": claimed_result, "computed_result": _fraction_text(actual),
            "explanation": "The stated result matches the evaluated expression." if correct
            else f"The expression evaluates to {_fraction_text(actual)}, not {claimed_result}."}


_UNITS = {
    "m": ("length", Fraction(1)), "km": ("length", Fraction(1000)),
    "cm": ("length", Fraction(1, 100)), "mm": ("length", Fraction(1, 1000)),
    "kg": ("mass", Fraction(1)), "g": ("mass", Fraction(1, 1000)),
    "mg": ("mass", Fraction(1, 1_000_000)),
    "s": ("time", Fraction(1)), "min": ("time", Fraction(60)),
    "h": ("time", Fraction(3600)), "l": ("volume", Fraction(1)),
    "ml": ("volume", Fraction(1, 1000)),
}


def convert_unit(value: str, source_unit: str, target_unit: str) -> dict:
    source, target = source_unit.strip().lower(), target_unit.strip().lower()
    if source not in _UNITS or target not in _UNITS:
        return {"status": "unsupported_unit", "reason": "One or both units are not in NOVA's explicit conversion registry."}
    source_dim, source_factor = _UNITS[source]
    target_dim, target_factor = _UNITS[target]
    if source_dim != target_dim:
        return {"status": "dimension_mismatch", "reason": "Units belong to different physical dimensions."}
    try:
        number = safe_evaluate(value)
    except ValueError as exc:
        return {"status": "not_verifiable", "reason": str(exc)}
    return {"status": "verified", "value": _fraction_text(number * source_factor / target_factor),
            "unit": target, "dimension": source_dim}


def _parse_formula(formula: str) -> dict[str, int]:
    text = formula.strip()
    if not text or len(text) > 100:
        raise ValueError("Empty or oversized chemical formula.")
    token_re = re.compile(r"([A-Z][a-z]?|\d+|[()])")
    tokens = token_re.findall(text)
    if "".join(tokens) != text:
        raise ValueError("Unsupported chemical formula syntax.")
    stack, i = [{}], 0
    while i < len(tokens):
        token = tokens[i]
        if token == "(":
            stack.append({})
            i += 1
        elif token == ")":
            if len(stack) == 1:
                raise ValueError("Unmatched closing parenthesis.")
            group = stack.pop()
            i += 1
            multiplier = int(tokens[i]) if i < len(tokens) and tokens[i].isdigit() else 1
            if not 1 <= multiplier <= 1000:
                raise ValueError("Formula multiplier is outside the supported range.")
            if i < len(tokens) and tokens[i].isdigit():
                i += 1
            for element, count in group.items():
                stack[-1][element] = stack[-1].get(element, 0) + count * multiplier
        elif re.fullmatch(r"[A-Z][a-z]?", token):
            element = token
            i += 1
            count = int(tokens[i]) if i < len(tokens) and tokens[i].isdigit() else 1
            if not 1 <= count <= 1000:
                raise ValueError("Element count is outside the supported range.")
            if i < len(tokens) and tokens[i].isdigit():
                i += 1
            stack[-1][element] = stack[-1].get(element, 0) + count
        else:
            raise ValueError("Unexpected number in chemical formula.")
    if len(stack) != 1:
        raise ValueError("Unclosed parenthesis.")
    return stack[0]


def verify_chemical_equation(equation: str) -> dict:
    if not isinstance(equation, str) or len(equation) > 500:
        return {"status": "not_verifiable", "reason": "Equation is empty or too long."}
    arrow = "->" if "->" in equation else ("=" if "=" in equation else None)
    if not arrow:
        return {"status": "not_verifiable", "reason": "Use a simple equation with -> or =."}
    left, right = equation.split(arrow, 1)

    def side_counts(side):
        total = {}
        parts = side.split("+")
        if not parts or len(parts) > 12:
            raise ValueError("Unsupported number of compounds.")
        for part in parts:
            match = re.fullmatch(r"\s*(\d*)\s*([A-Za-z0-9()]+)\s*", part)
            if not match:
                raise ValueError("Use formulas with optional integer coefficients.")
            coefficient = int(match.group(1) or "1")
            if not 1 <= coefficient <= 1000:
                raise ValueError("Coefficient is outside the supported range.")
            for element, count in _parse_formula(match.group(2)).items():
                total[element] = total.get(element, 0) + coefficient * count
        return total
    try:
        lhs, rhs = side_counts(left), side_counts(right)
    except ValueError as exc:
        return {"status": "not_verifiable", "reason": str(exc)}
    elements = sorted(set(lhs) | set(rhs))
    differences = {e: {"left": lhs.get(e, 0), "right": rhs.get(e, 0)}
                   for e in elements if lhs.get(e, 0) != rhs.get(e, 0)}
    return {"status": "balanced" if not differences else "unbalanced",
            "left_atom_counts": lhs, "right_atom_counts": rhs, "differences": differences,
            "note": "Atom-count check only; it does not determine reaction feasibility or correct coefficients."}



def verify_ratio(first: str, second: str, expected_first: str, expected_second: str) -> dict:
    """Check whether two values preserve a proposed ratio, using exact fractions."""
    try:
        a, b = safe_evaluate(first), safe_evaluate(second)
        x, y = safe_evaluate(expected_first), safe_evaluate(expected_second)
    except ValueError as exc:
        return {"status": "not_verifiable", "reason": str(exc)}
    if b == 0 or y == 0:
        return {"status": "not_verifiable", "reason": "A ratio denominator cannot be zero."}
    actual_ratio, expected_ratio = a / b, x / y
    return {"status": "verified" if actual_ratio == expected_ratio else "mismatch",
            "actual_ratio": _fraction_text(actual_ratio),
            "expected_ratio": _fraction_text(expected_ratio)}


def verify_percentage(part: str, whole: str, claimed_percent: str) -> dict:
    """Check a claimed percentage for a non-zero whole."""
    try:
        p, w, claimed = safe_evaluate(part), safe_evaluate(whole), safe_evaluate(claimed_percent)
    except ValueError as exc:
        return {"status": "not_verifiable", "reason": str(exc)}
    if w == 0:
        return {"status": "not_verifiable", "reason": "The whole cannot be zero."}
    actual = p * 100 / w
    return {"status": "verified" if actual == claimed else "mismatch",
            "computed_percent": _fraction_text(actual),
            "claimed_percent": _fraction_text(claimed)}

def _extract_arithmetic_claims(answer: str) -> list[dict]:
    claims = []
    for line in answer.splitlines()[:80]:
        match = re.fullmatch(r"\s*([0-9().+\-*/% ]{1,120})\s*=\s*(-?\d+(?:\.\d+)?)\s*", line)
        if match:
            claims.append(verify_arithmetic_claim(match.group(1).strip(), match.group(2)))
    return claims[:20]


def build_scientific_verification(question: str, answer: str) -> dict:
    arithmetic = _extract_arithmetic_claims(answer if isinstance(answer, str) else "")
    return {"schema": SCHEMA, "status": "checks_available" if arithmetic else "limited_checks",
            "arithmetic_claims": arithmetic,
            "summary": {"arithmetic_claims_checked": len(arithmetic),
                        "arithmetic_mismatches": sum(row.get("status") == "mismatch" for row in arithmetic)},
            "limitations": [
                "Only explicit, narrowly formatted arithmetic equalities are checked automatically.",
                "Unit conversion and chemical equation functions require explicit structured inputs; they are not guessed from prose.",
                "This deterministic verifier does not prove scientific explanations, assumptions, data quality, or overall answer correctness.",
                "Chemical formula parsing supports element symbols and parentheses, not charges, hydrates, isotopes, or reaction mechanisms.",
            ]}
