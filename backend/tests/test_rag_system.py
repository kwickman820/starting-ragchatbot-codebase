"""Tests for how RAGSystem handles content-related queries."""
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from config import config
from rag_system import RAGSystem
from tests.conftest import make_response, text_block, tool_use_block

MCP_TITLE = "MCP: Build Rich-Context AI Apps with Anthropic"


@pytest.fixture
def rag(real_chroma_path):
    cfg = replace(config, CHROMA_PATH=real_chroma_path, ANTHROPIC_API_KEY="test-key")
    system = RAGSystem(cfg)
    system.ai_generator.client = MagicMock()
    return system


def _script_search_then_answer(rag, tool_input, answer="MCP is a protocol."):
    rag.ai_generator.client.messages.create.side_effect = [
        make_response([tool_use_block("search_course_content", tool_input)], stop_reason="tool_use"),
        make_response([text_block(answer)]),
    ]


def test_content_query_returns_answer_and_sources(rag):
    _script_search_then_answer(rag, {"query": "What is MCP?", "course_name": "MCP"})
    answer, sources = rag.query("What is MCP?")

    assert answer == "MCP is a protocol."
    assert sources, "content query should return sources"
    assert all(set(s) == {"label", "url"} for s in sources)
    assert all(s["label"].startswith(MCP_TITLE) for s in sources)


def test_search_results_reach_claude(rag):
    _script_search_then_answer(rag, {"query": "What is MCP?", "course_name": "MCP"})
    rag.query("What is MCP?")
    second = rag.ai_generator.client.messages.create.call_args_list[1].kwargs
    tool_result = second["messages"][-1]["content"][0]["content"]
    assert f"[{MCP_TITLE}" in tool_result


def test_sources_reset_between_queries(rag):
    _script_search_then_answer(rag, {"query": "What is MCP?"})
    rag.query("What is MCP?")
    rag.ai_generator.client.messages.create.side_effect = None
    rag.ai_generator.client.messages.create.return_value = make_response([text_block("Hello")])
    _, sources = rag.query("hi")
    assert sources == []


def test_history_recorded_for_session(rag):
    sid = rag.session_manager.create_session()
    _script_search_then_answer(rag, {"query": "What is MCP?"})
    rag.query("What is MCP?", session_id=sid)
    history = rag.session_manager.get_conversation_history(sid)
    assert "What is MCP?" in history and "MCP is a protocol." in history


def test_content_query_with_bad_tool_args_does_not_raise(rag):
    _script_search_then_answer(rag, {"query": "MCP", "unknown_arg": True}, answer="Couldn't search.")
    answer, _ = rag.query("What is MCP?")
    assert answer == "Couldn't search."


# ---- Live end-to-end (real API + real index) ------------------------------

@pytest.fixture
def live_rag(live_enabled, real_chroma_path):
    return RAGSystem(replace(config, CHROMA_PATH=real_chroma_path))


@pytest.mark.live
def test_live_general_question(live_rag):
    answer, _ = live_rag.query("What is 2 + 2? Answer without searching.")
    assert answer


@pytest.mark.live
def test_live_content_question(live_rag):
    answer, sources = live_rag.query("What is covered in lesson 1 of the MCP course?")
    assert answer
    assert sources
