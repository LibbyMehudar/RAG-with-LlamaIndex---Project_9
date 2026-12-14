# RAG with LlamaIndex — Project_2 docs

A RAG application over the `.md` files that AI coding tools (Claude Code, GitHub Copilot)
wrote for the `expense-tracker` project (`Project_2`).

Stack: LlamaIndex, Cohere (embeddings, rerank, LLM), Pinecone, Gradio.

## Purpose

Agentic coding tools keep their own documentation as `.md` files: instructions, specs,
plans, decisions and notes. Each tool keeps them in its own folders, and developers rarely
read them closely.

This project collects those files from several tools into one knowledge layer, so you can
ask questions about them in a chat. It helps you:

- see what the AI tools base their decisions on (rules, decisions, warnings);
- help new developers who join the project understand what is going on.

The system picks the right kind of search for each question:

- **Semantic search** (Pinecone + Cohere rerank) for "how / why / explain" questions.
- **Structured query** over items extracted from the docs (`data/extracted.json`) for
  full lists, the most recent version of something, and time ranges, where semantic
  search is not reliable.

## Quick start

```bash
uv sync
# create .env (see Setup below)
uv run prepare.py    # load, chunk, embed and index the md files in Pinecone
uv run extract.py    # extract decisions / rules / warnings / changes to data/extracted.json
uv run app.py        # chat UI at http://127.0.0.1:7860

# later, after the md files change:
uv run sync.py       # re-index / re-extract only the files that changed
```

## Workflow diagram

![Workflow diagram](docs/workflow-diagram.png)

Interactive version: [docs/workflow-diagram.html](docs/workflow-diagram.html).
Design discussion: [docs/workflow-design.md](docs/workflow-design.md).

## Example questions

The docs are mostly in Hebrew, and the agent answers in the language of the question.

**Semantic path** (how / why / explain):

- איך מתקינים ומריצים את המערכת?
- למה הוחלט לשמור סכומים כ-`Decimal` ולא כ-`float`?
- איך עובדת השמירה האטומית של קובץ הנתונים?
- What is the layered architecture of the project?

**Structured path** (lists, latest, time ranges):

- תן לי רשימה של כל ההחלטות הטכניות שהתקבלו בפרויקט.
- אילו אזהרות ברמת חומרה גבוהה קיימות?
- אילו שינויים נעשו בשבוע האחרון?
- מה הכללים שהוגדרו לגבי בדיקות?
- List all the rules that Copilot was given.

**Validation examples:**

- An empty or very short question is rejected before any API call.
- A question with no matching items in the structured data falls back to semantic search.
- A question with weak matches gets a second search with a rewritten query, and the answer
  is marked as low confidence if the match is still weak.

Every answer shows which path was used and its sources (tool, file, section / line range).

## Sources

| source_tool | files |
|-------------|-------|
| `claude`  | `CLAUDE.md`, `docs/claude/*.md` |
| `copilot` | `.github/copilot-instructions.md`, `docs/copilot/*.md` |

## Setup

`.env`:

```
COHERE_API_KEY=...
PINECONE_API_KEY=...
# optional
SOURCE_PROJECT_DIR=C:\Libby School\AI Malka Brook\Project_2
PINECONE_INDEX_NAME=first
PINECONE_NAMESPACE=project-2-docs
COHERE_LLM_MODEL=command-a-03-2025
```

```bash
uv sync
```

## Stage A — MVP: semantic search

### Part 1: data preparation — `prepare.py`

```bash
uv run prepare.py
```

1. **Loading** — `SimpleDirectoryReader`, one file at a time (file list per tool in `sources.py`).
2. **Chunking** — `MarkdownNodeParser` (one node per section) then `SentenceSplitter` (1024 / 100).
3. **Embedding** — Cohere `embed-multilingual-v3.0` (the docs are mostly Hebrew; 1024 dims).
4. **VectorStoreIndex** + **Pinecone** — index `first`, namespace `project-2-docs`.
   `prepare.py` is a full rebuild: old vectors in the namespace are deleted first.
   The pipeline code is in `src/rag_with_llamaindex_project_2/indexing.py`.

Metadata on every chunk: `source_tool`, `file_name`, `file_path`, `last_modified`,
`section_title`, `header_path`.

### Part 2: querying — `app.py`

```bash
uv run app.py      # http://127.0.0.1:7860
```

`src/rag_with_llamaindex_project_2/rag.py`:

1. **Retrieve** — `VectorIndexRetriever`, top 10 from Pinecone.
2. **Postprocess** — `CohereRerank` (`rerank-v4.0-pro`, top 5), then `SimilarityPostprocessor`
   drops chunks with score < 0.1. `rerank-v3.5` gave very low scores for Hebrew questions,
   so v4.0-pro was chosen.
3. **Synthesize** — `get_response_synthesizer` (compact) with Cohere `command-a-03-2025`
   and a prompt that answers in the question's language and cites tool + file.

> Note: a Cohere **Trial** key is limited to 10 calls/minute. One question uses about 3 calls.

## Stage B — Event-driven Workflow

`src/rag_with_llamaindex_project_2/workflow.py` rewrites the stage A pipeline as a
LlamaIndex `Workflow`. `app.py` now runs the workflow.

Steps: `validate_input → retrieve → rerank → evaluate → (rewrite_query → retrieve …) → synthesize`

- Validations: empty / too short / too long question, no results, low confidence
  (top rerank score < 0.5).
- Routing: on no results or low confidence, the LLM writes a new query from a different
  angle (once); results of both searches are merged. If confidence is still low the answer
  is returned with a warning.
- State (`RAGState`, typed): original question, rewrite counter, queries tried.

Design discussion (steps, LLM vs. code, State vs. Event): [docs/workflow-design.md](docs/workflow-design.md).

## Stage C — Data extraction + routing

### Extraction — `extract.py`

```bash
uv run extract.py      # ~2 minutes (trial key: 7s between LLM calls)
```

- Schema (`schema.py`): `decisions`, `rules`, `warnings`, `changes`. Every item has
  `id`, `source` (`tool`, `file`, `anchor` = heading, `line_range`), `observed_at`, `tags`.
- One structured-extraction call per file (`llm.structured_predict` with a Pydantic model,
  JSON mode — Cohere function calling fails on nested lists).
- `observed_at` = a date stated in the section, otherwise the file's last-modified date.
  `line_range` is computed in code from the heading, not by the LLM.
- Output: `data/extracted.json` (with `schema_version`, `generated_at`, and every source file
  with `last_modified` and `sha256` hash).

### Routing (in the workflow)

`validate_input → route → semantic path (stage B) | structured path`

- **route** — `LLMSingleSelector` picks `semantic` (how / why / explain) or `structured`
  (full lists, most recent version, time ranges, counting).
- **structured_query** — the LLM turns the question into a `StructuredQuery` filter
  (item types, tool, keywords, tags, since/until, severity, change type, latest only);
  the filter runs in plain Python on the JSON.
  If nothing matches (or the filter is invalid) → fallback to the semantic path.
- **structured_answer** — the LLM answers from the matching items only, with ids, files
  and line ranges as sources.

Every answer shows which route was used.

## Keeping the index in sync with the md files — `sync.py`

The md files keep changing while the AI tools work. Rebuilding everything each time
costs many API calls (every chunk is embedded again, every file goes through the LLM),
so `sync.py` only handles what changed.

```bash
uv run sync.py               # sync once: Pinecone index + extracted.json
uv run sync.py --dry-run     # show what changed, no API calls
uv run sync.py --watch 60    # keep running, check every 60 seconds
uv run sync.py --only index  # or --only extraction
uv run sync.py --full        # rebuild everything
```

How it works (`src/rag_with_llamaindex_project_2/sync.py`):

1. **Detect changes:** the sha256 hash of every md file is compared with the hash
   recorded the last time the file was processed. Each file is added, modified,
   deleted or unchanged. Hashes, not modification times, so saving a file without
   changing it costs nothing.
2. **Vector index:** `data/index_manifest.json` records, per file, its hash and the ids of
   its vectors in Pinecone.
   - added / modified: the file is chunked and embedded again. Ids are deterministic
     (`<file key>#<file key>-<chunk number>`), so a modified file overwrites its own
     vectors. If it got shorter, the leftover chunks are deleted.
   - deleted: its vectors are deleted by id.
3. **Structured data:** `extracted.json` already holds every file's hash (`sources`).
   - added / modified: one LLM extraction call for that file. Its old items are replaced.
     Items of other files keep their ids, and new items get new ids (never reused).
   - deleted: its items are removed.
4. **Validations:**
   - A missing docs folder (for example a wrong `SOURCE_PROJECT_DIR`) stops the run
     instead of being treated as "all files deleted".
   - With no manifest, a broken one, or a different index / namespace / embedding model /
     project folder, a partial update is not safe, so a full rebuild runs.
   - Both files are saved after every source file. If a run stops in the middle (network,
     rate limit), the next run sees the old hash and processes that file again. If the LLM
     call fails, the file's old items are kept.

The app reads `extracted.json` on every question and Pinecone is remote, so a sync
takes effect in the running app with no restart.

## Tests

```bash
uv run pytest
```

`tests/test_sync.py` checks the sync offline, using a temporary project folder.
Pinecone and the LLM are replaced by in-memory fakes; loading, chunking and the real
`PineconeVectorStore` code run as usual.
