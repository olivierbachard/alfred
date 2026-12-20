import ast
import math
import operator
from collections.abc import Callable

from alfred.agent.tools import ToolError

# The model writes the expression, so it's untrusted input: these limits keep one
# call from using all the memory or CPU of the process.
MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 100
MAX_RESULT_BITS = 10_000

BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}

UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def calculate(expression: str) -> int | float:
    """Evaluate an arithmetic expression and return the result.
    Use it for any calculation instead of computing it yourself.
    Supports numbers, + - * / ** %, and parentheses, but no variables or
    functions, for example "(1234 * 5678 - 99) / 3".
    """
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ToolError(
            f"Expression too long: at most {MAX_EXPRESSION_LENGTH} characters"
        )

    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError):
        raise ToolError(f"Invalid expression: {expression}") from None

    try:
        return _evaluate(tree.body)
    except ZeroDivisionError:
        raise ToolError("Division by zero") from None
    except OverflowError:
        raise ToolError("Result too large") from None


def _evaluate(node: ast.expr) -> int | float:
    # Allow-list: any node type not handled here is rejected, so names, calls,
    # and attributes can never run.
    if isinstance(node, ast.Constant):
        value = node.value
        # bool is a subclass of int, so reject it first.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolError(f"Not a number: {value!r}")
        return value

    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ToolError(f"Exponent too large: at most {MAX_EXPONENT}")

        result = BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(result, complex):
            # A negative number to a fractional power, such as (-8) ** 0.5.
            raise ToolError("Result is not a real number")
        if isinstance(result, int) and result.bit_length() > MAX_RESULT_BITS:
            raise ToolError("Result too large")
        if isinstance(result, float) and not math.isfinite(result):
            # Float multiplication overflows to inf instead of raising.
            raise ToolError("Result too large")
        return result

    raise ToolError(
        "Expression not allowed: use only numbers, + - * / ** %, and parentheses"
    )
