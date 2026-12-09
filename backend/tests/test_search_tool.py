"""Tests for CourseSearchTool.execute output."""
from unittest.mock import MagicMock

from search_tools import CourseSearchTool, ToolManager
from vector_store import SearchResults

from tests.conftest import TEST_COURSE


def test_plain_query_returns_formatted_results(temp_store):
    tool = CourseSearchTool(temp_store)
    out = tool.execute(query="what are fixtures")

    assert isinstance(out, str)
    assert f"[{TEST_COURSE.title} - Lesson 1]" in out
    assert "fixtures" in out.lower()


def test_sources_are_label_url_dicts_deduplicated(temp_store):
    tool = CourseSearchTool(temp_store)
    tool.execute(query="fixtures and mocking")

    labels = [s["label"] for s in tool.last_sources]
    assert len(labels) == len(set(labels)), "sources should be one per lesson"
    by_label = {s["label"]: s["url"] for s in tool.last_sources}
    assert by_label[f"{TEST_COURSE.title} - Lesson 1"] == "https://example.com/pytest/lesson1"
    assert by_label[f"{TEST_COURSE.title} - Lesson 2"] == "https://example.com/pytest/lesson2"


def test_partial_course_name_resolves(temp_store):
    tool = CourseSearchTool(temp_store)
    out = tool.execute(query="fixtures", course_name="Pytest")
    assert TEST_COURSE.title in out


def test_lesson_filter_restricts_results(temp_store):
    tool = CourseSearchTool(temp_store)
    out = tool.execute(query="tests", course_name="Pytest", lesson_number=2)
    assert "Lesson 2]" in out
    assert "Lesson 1]" not in out
    assert [s["label"] for s in tool.last_sources] == [f"{TEST_COURSE.title} - Lesson 2"]


def test_empty_results_message(temp_store):
    tool = CourseSearchTool(temp_store)
    out = tool.execute(query="anything", course_name="Pytest", lesson_number=99)
    assert out.startswith("No relevant content found")
    assert "lesson 99" in out


def test_store_error_is_returned_as_string():
    store = MagicMock()
    store.search.return_value = SearchResults.empty("Search error: boom")
    tool = CourseSearchTool(store)
    assert tool.execute(query="x") == "Search error: boom"


def test_tool_manager_dispatch_and_reset(temp_store):
    manager = ToolManager()
    manager.register_tool(CourseSearchTool(temp_store))
    out = manager.execute_tool("search_course_content", query="mocking")
    assert "Lesson" in out
    assert manager.get_last_sources()
    manager.reset_sources()
    assert manager.get_last_sources() == []


def test_real_index_returns_results(real_store_copy):
    """Uses the real indexed docs and config.MAX_RESULTS: catches index/config breakage."""
    tool = CourseSearchTool(real_store_copy)
    out = tool.execute(query="What is MCP?", course_name="MCP")
    assert not out.startswith("No relevant content found"), out
    assert not out.startswith("Search error"), out
    assert "MCP: Build Rich-Context AI Apps with Anthropic" in out
    assert tool.last_sources and all(s["url"] for s in tool.last_sources)
