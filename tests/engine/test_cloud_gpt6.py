"""GPT-6 accepts Chat Completions tools only with reasoning turned off."""

import pytest

from openjarvis.engine.cloud import _allow_openai_tools, _is_openai_reasoning_model

TOOLS = [{"type": "function", "function": {"name": "x", "parameters": {}}}]


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-sol", "gpt-5.6-luna"])
def test_tools_turn_reasoning_off(model):
    kwargs = {"tools": TOOLS}
    _allow_openai_tools(model, kwargs)
    assert kwargs["reasoning_effort"] == "none"


@pytest.mark.parametrize(
    ("model", "kwargs"), [("gpt-6-luna", {}), ("gpt-4o", {"tools": TOOLS})]
)
def test_other_requests_are_unchanged(model, kwargs):
    before = dict(kwargs)
    _allow_openai_tools(model, kwargs)
    assert kwargs == before


def test_gpt6_omits_temperature():
    assert _is_openai_reasoning_model("gpt-6-luna")
