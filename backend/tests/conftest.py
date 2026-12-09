import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from models import Course, CourseChunk, Lesson  # noqa: E402
from vector_store import VectorStore  # noqa: E402

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
REAL_CHROMA = BACKEND_DIR / "chroma_db"

TEST_COURSE = Course(
    title="Intro to Testing with Pytest",
    course_link="https://example.com/pytest-course",
    instructor="Test Instructor",
    lessons=[
        Lesson(lesson_number=1, title="Fixtures", lesson_link="https://example.com/pytest/lesson1"),
        Lesson(lesson_number=2, title="Mocking", lesson_link="https://example.com/pytest/lesson2"),
    ],
)

TEST_CHUNKS = [
    CourseChunk(content="Lesson 1 content: Pytest fixtures provide reusable setup for tests.",
                course_title=TEST_COURSE.title, lesson_number=1, chunk_index=0),
    CourseChunk(content="Fixtures can be scoped per function, module, or session.",
                course_title=TEST_COURSE.title, lesson_number=1, chunk_index=1),
    CourseChunk(content="Lesson 2 content: unittest.mock replaces objects with fakes during tests.",
                course_title=TEST_COURSE.title, lesson_number=2, chunk_index=2),
]


@pytest.fixture
def temp_store(tmp_path):
    """A real VectorStore in a temp dir, seeded with one small course."""
    store = VectorStore(str(tmp_path / "chroma"), EMBEDDING_MODEL, max_results=5)
    store.add_course_metadata(TEST_COURSE)
    store.add_course_content(TEST_CHUNKS)
    return store


@pytest.fixture
def real_chroma_path(tmp_path):
    """Copy of the real index so tests never mutate backend/chroma_db."""
    if not REAL_CHROMA.exists():
        pytest.skip("backend/chroma_db not built; start the app once to index docs/")
    dest = tmp_path / "chroma_real"
    shutil.copytree(REAL_CHROMA, dest)
    return str(dest)


@pytest.fixture
def real_store_copy(real_chroma_path):
    from config import config
    return VectorStore(real_chroma_path, config.EMBEDDING_MODEL, config.MAX_RESULTS)


# ---- Fake Anthropic response builders -------------------------------------

def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name, input, id="toolu_test_1"):
    return SimpleNamespace(type="tool_use", name=name, input=input, id=id)


def make_response(content, stop_reason="end_turn"):
    return SimpleNamespace(content=content, stop_reason=stop_reason)


@pytest.fixture
def live_enabled():
    if os.getenv("RUN_LIVE") != "1":
        pytest.skip("set RUN_LIVE=1 to run live API tests")
    from config import config
    if not config.ANTHROPIC_API_KEY:
        pytest.skip("ANTHROPIC_API_KEY not set")
