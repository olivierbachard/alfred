import time

import pytest

from alfred.agent.tools import ToolError
from alfred.tools.calculator import calculate


class TestCalculateTool:
    @pytest.mark.parametrize(
        ("expression", "expected"),
        [
            pytest.param("2 + 3", 5, id="add"),
            pytest.param("2 - 3", -1, id="subtract"),
            pytest.param("1234 * 5678", 7_006_652, id="multiply"),
            pytest.param("7 / 2", 3.5, id="divide"),
            pytest.param("2 ** 10", 1024, id="power"),
            pytest.param("17 % 5", 2, id="modulo"),
            pytest.param("-4 + 1", -3, id="unary-minus"),
            pytest.param("+4", 4, id="unary-plus"),
            pytest.param("(2 + 3) * 4", 20, id="parentheses"),
            pytest.param("2 + 3 * 4", 14, id="precedence"),
            pytest.param("1.5 * 2", 3.0, id="decimal"),
            pytest.param("1234 * 5678 - 99", 7_006_553, id="goal-question"),
        ],
    )
    def test_evaluates_supported_operators(self, expression, expected):
        assert calculate(expression) == expected

    @pytest.mark.parametrize(
        "expression",
        [
            pytest.param("__import__('os').getcwd()", id="call"),
            pytest.param("x + 1", id="name"),
            pytest.param("(1).real", id="attribute"),
            pytest.param("'a' * 3", id="string"),
            pytest.param("True + 1", id="bool"),
            pytest.param("1 < 2", id="comparison"),
            pytest.param("[1, 2]", id="list"),
            pytest.param("2 // 3", id="floor-division"),
        ],
    )
    def test_rejects_expressions_outside_the_allow_list(self, expression):
        with pytest.raises(ToolError):
            calculate(expression)

    def test_tells_the_model_a_call_is_not_allowed(self):
        with pytest.raises(ToolError, match="Expression not allowed"):
            calculate("__import__('os').getcwd()")

    @pytest.mark.parametrize(
        ("expression", "message"),
        [
            pytest.param("1 / 0", "Division by zero", id="divide"),
            pytest.param("1 % 0", "Division by zero", id="modulo"),
            pytest.param("2 +", "Invalid expression", id="syntax"),
            pytest.param("1" * 201, "Expression too long", id="too-long"),
            pytest.param("(-8) ** 0.5", "not a real number", id="complex"),
            pytest.param("1e308 * 10", "Result too large", id="float-overflow"),
        ],
    )
    def test_returns_an_error_text_for_the_model(self, expression, message):
        with pytest.raises(ToolError, match=message):
            calculate(expression)

    @pytest.mark.parametrize(
        "expression",
        [
            pytest.param("9 ** 9 ** 9", id="huge-exponent"),
            pytest.param("(10 ** 100) ** 100 * 10 ** 100", id="huge-result"),
        ],
    )
    def test_rejects_huge_powers_within_a_second(self, expression):
        start = time.monotonic()
        with pytest.raises(ToolError, match="too large"):
            calculate(expression)
        assert time.monotonic() - start < 1
