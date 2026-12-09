# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A RAG chatbot that answers questions about course transcripts in `docs/`. FastAPI backend (`backend/`) serves both the JSON API and the static vanilla-JS frontend (`frontend/`). Claude generates answers and retrieves context through tool use against a ChromaDB vector store.

## Commands

Always use `uv` (Python ≥3.13) to run the server and manage dependencies; never use pip directly or call python directly.

```bash
uv sync                                          # install dependencies
./run.sh                                         # start the app (from repo root)
cd backend && uv run uvicorn app:app --reload --port 8000   # equivalent manual start
```

- UI: http://localhost:8000 · API docs: http://localhost:8000/docs
- Requires `ANTHROPIC_API_KEY` in a `.env` at the repo root (copy `.env.example`). Without it, every `/api/query` returns 500 "Could not resolve authentication method". `.env` is read only at process start, so restart the server after changing it.
- The backend must be run from inside `backend/`: `config.py` uses `./chroma_db`, and `app.py` uses `../docs` and `../frontend` as relative paths.

There is no test suite, linter, or formatter configured.

## Architecture

**Query path:** `frontend/script.js` → `POST /api/query` (`app.py`) → `RAGSystem.query()` → `AIGenerator.generate_response()` → Claude decides whether to call the `search_course_content` tool → `ToolManager` → `CourseSearchTool` → `VectorStore.search()` → results go back to Claude for a final answer.

Key behaviors that span files:

- **Retrieval is tool-driven, not automatic.** `RAGSystem` never searches directly; Claude chooses to call the tool, and the system prompt in `ai_generator.py` limits it to one search per query. `_handle_tool_execution` performs exactly one tool round, then makes a final call *without* tools, so multi-step searches are not supported.
- **Sources travel via side channel.** `CourseSearchTool._format_results` stores `last_sources` on the tool instance; `RAGSystem.query()` pulls them through `ToolManager.get_last_sources()` and then calls `reset_sources()`. New tools that should surface sources need a `last_sources` attribute.
- **Two Chroma collections** in `vector_store.py`:
  - `course_catalog`: one doc per course (title as both ID and document; lessons stored as a JSON string in `lessons_json` metadata). Used for fuzzy course-name resolution via semantic search (`_resolve_course_name`).
  - `course_content`: text chunks with `course_title` / `lesson_number` / `chunk_index` metadata, filtered by `_build_filter`.
- **Course title is the primary key** across both collections. On startup `add_course_folder("../docs")` skips any course whose title already exists, so editing a transcript won't re-index it. Delete `backend/chroma_db/` (or call `add_course_folder` with `clear_existing=True`) to rebuild.
- **Conversation history** (`session_manager.py`) is in-memory only, capped at `MAX_HISTORY` exchanges, and injected into the *system prompt* as text, not as prior messages.

## Document format

`document_processor.py` expects course files (`.txt`/`.pdf`/`.docx` extensions are accepted, but all are read as text) shaped like:

```
Course Title: <title>
Course Link: <url>
Course Instructor: <name>

Lesson 0: <lesson title>
Lesson Link: <url>
<transcript text...>
```

Content is split into sentence-based chunks (`CHUNK_SIZE` 800 chars, `CHUNK_OVERLAP` 100) per lesson. Chunk text is prefixed with context inconsistently: for most lessons only the first chunk gets `Lesson N content:`, while every chunk of the *last* lesson gets `Course <title> Lesson N content:`. Tunables (model, chunk sizes, `MAX_RESULTS`, embedding model `all-MiniLM-L6-v2`) live in `backend/config.py`.

## Frontend

Plain HTML/CSS/JS with no build step. `app.py` mounts the frontend with standard `StaticFiles` (the `DevStaticFiles` no-cache class is defined but unused), so `index.html` uses `?v=N` query strings for cache busting; bump them when changing `script.js`/`style.css`.
