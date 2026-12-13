# RAG with LlamaIndex — Project_2 docs

A RAG application over the `.md` files that AI coding tools (Claude Code, GitHub Copilot)
wrote for the `expense-tracker` project (`Project_2`).

Stack: LlamaIndex, Cohere (embeddings, rerank, LLM), Pinecone, Gradio.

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

1. **Loading** — `SimpleDirectoryReader` per tool.
2. **Chunking** — `MarkdownNodeParser` (one node per section) then `SentenceSplitter` (1024 / 100).
3. **Embedding** — Cohere `embed-multilingual-v3.0` (the docs are mostly Hebrew; 1024 dims).
4. **VectorStoreIndex** + **Pinecone** — index `first`, namespace `project-2-docs`.
   Old vectors in the namespace are deleted first, so re-running does not duplicate.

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
