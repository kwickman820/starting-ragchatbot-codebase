"""Tests for AIGenerator's tool-calling loop, with a mocked Anthropic client."""
from unittest.mock import MagicMock

import pytest

from ai_generator import AIGenerator
from tests.conftest import make_response, text_block, tool_use_block

TOOLS = [{"name": "search_course_content", "description": "d",
          "input_schema": {"type": "object", "properties": {}}}]


@pytest.fixture
def generator():
    gen = AIGenerator(api_key="test-key", model="test-model")
    gen.client = MagicMock()
    return gen


def _tool_round(generator, answer="Final answer"):
    generator.client.messages.create.side_effect = [
        make_response([tool_use_block("search_course_content", {"query": "MCP"})],
                      stop_reason="tool_use"),
        make_response([text_block(answer)]),
    ]
    manager = MagicMock()
    manager.execute_tool.return_value = "[Course - Lesson 1]\nsome content"
    out = generator.generate_response("q", tools=TOOLS, tool_manager=manager)
    return out, manager


def test_direct_answer_without_tools(generator):
    generator.client.messages.create.return_value = make_response([text_block("Hi")])
    assert generator.generate_response("hello", tools=TOOLS) == "Hi"
    assert generator.client.messages.create.call_count == 1


def test_tool_use_executes_tool_and_returns_final_text(generator):
    out, manager = _tool_round(generator)
    assert out == "Final answer"
    manager.execute_tool.assert_called_once_with("search_course_content", query="MCP")


def test_tool_result_sent_with_matching_id(generator):
    _tool_round(generator)
    second = generator.client.messages.create.call_args_list[1].kwargs
    result_msg = second["messages"][-1]
    assert result_msg["role"] == "user"
    assert result_msg["content"][0]["type"] == "tool_result"
    assert result_msg["content"][0]["tool_use_id"] == "toolu_test_1"


def test_followup_request_includes_tools(generator):
    """The API rejects requests containing tool_use/tool_result blocks without `tools`."""
    _tool_round(generator)
    second = generator.client.messages.create.call_args_list[1].kwargs
    assert "tools" in second, "final request omits `tools` despite tool_use blocks in history"


def test_text_before_tool_use_block(generator):
    """Claude often emits a text preamble before the tool_use block."""
    generator.client.messages.create.side_effect = [
        make_response([text_block("Let me search."),
                       tool_use_block("search_course_content", {"query": "MCP"})],
                      stop_reason="tool_use"),
        make_response([text_block("Answer")]),
    ]
    manager = MagicMock()
    manager.execute_tool.return_value = "content"
    assert generator.generate_response("q", tools=TOOLS, tool_manager=manager) == "Answer"


def test_tool_exception_does_not_crash(generator):
    generator.client.messages.create.side_effect = [
        make_response([tool_use_block("search_course_content", {"query": "MCP", "bogus": 1})],
                      stop_reason="tool_use"),
        make_response([text_block("Sorry, search failed")]),
    ]
    manager = MagicMock()
    manager.execute_tool.side_effect = TypeError("unexpected keyword argument 'bogus'")
    out = generator.generate_response("q", tools=TOOLS, tool_manager=manager)
    assert out == "Sorry, search failed"
    result = generator.client.messages.create.call_args_list[1].kwargs["messages"][-1]["content"][0]
    assert result.get("is_error") is True
