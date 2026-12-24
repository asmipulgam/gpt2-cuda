"""Exact arithmetic for the demo app. Independent of GPT-2 and of the CUDA kernels.

`solve(text)` finds the single arithmetic expression in a prompt such as
"What is 23 * 47?" and returns (expression, answer), or None if there isn't
exactly one it can fully understand. Input is parsed with `ast` and only
arithmetic nodes are evaluated, so user text is never executed.
"""
import ast
from fractions import Fraction
import operator
import re

MAX_CHARS = 200
MAX_BITS = 10_000  # caps the size of any intermediate result (about 3000 digits)

_WORDS = [
    (r"\bmultiplied by\b|\btimes\b", "*"),
    (r"\bdivided by\b", "/"),
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
    (r"(?<=\d)\s*[xX]\s*(?=\d)", "*"),
    (r"(?<=\d),(?=\d{3}\b)", ""),  # 1,234 -> 1234
]
_SYMBOLS = str.maketrans({"×": "*", "·": "*", "÷": "/", "−": "-", "–": "-"})
_RUN = re.compile(r"[\d.+\-*/%() ]+")


def _power(base, exp):
    if exp.denominator != 1:
        raise ValueError("only whole-number exponents are supported")
    size = max(base.numerator.bit_length(), base.denominator.bit_length())
    if size * abs(exp) > MAX_BITS:
        raise ValueError("result too large")
    return base ** int(exp)


_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: _power,
}


def _evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(str(node.value))  # via str so 0.1 is exactly 1/10
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        result = Fraction(_BINARY[type(node.op)](_evaluate(node.left), _evaluate(node.right)))
        if max(result.numerator.bit_length(), result.denominator.bit_length()) > MAX_BITS:
            raise ValueError("result too large")
        return result
    raise ValueError("unsupported expression")


def _format(value):
    if value.denominator == 1:
        return str(value.numerator)
    for places in range(1, 13):  # exact if it terminates within 12 decimals
        scaled = value * 10 ** places
        if scaled.denominator == 1:
            sign = "-" if scaled < 0 else ""
            digits = str(abs(scaled.numerator)).zfill(places + 1)
            return f"{sign}{digits[:-places]}.{digits[-places:]}"
    return f"≈ {float(value):.10g}"


def solve(text):
    """Return (expression, answer) as strings, or None if there is nothing to calculate."""
    text = text.replace("^", "**").translate(_SYMBOLS)
    for pattern, symbol in _WORDS:
        text = re.sub(pattern, symbol, text, flags=re.IGNORECASE)
    if re.search(r"[\d%)]\s*of\b", text, flags=re.IGNORECASE):  # "20% of 50": % isn't modulo here
        return None

    runs = [m for m in _RUN.finditer(text)
            if re.search(r"\d", m[0]) and re.search(r"[+\-*/%]", m[0])]
    if len(runs) != 1:  # nothing to do, or ambiguous
        return None
    run = runs[0]
    # Touching a letter means we only caught part of it, e.g. "2 + 3y" or "sqrt(16) + 2".
    if re.search(r"\w$", text[:run.start()]) and not run[0].startswith(" "):
        return None
    if re.match(r"\w", text[run.end():]) and not run[0].endswith(" "):
        return None

    expression = run[0].strip()
    if len(expression) > MAX_CHARS:
        return None
    try:
        tree = ast.parse(expression, mode="eval").body
        if not any(isinstance(n, ast.BinOp) for n in ast.walk(tree)):
            return None  # a lone number such as "-2"
        return expression, _format(_evaluate(tree))
    except ZeroDivisionError:
        return expression, "undefined (division by zero)"
    except (SyntaxError, ValueError, OverflowError, RecursionError, MemoryError):
        return None
