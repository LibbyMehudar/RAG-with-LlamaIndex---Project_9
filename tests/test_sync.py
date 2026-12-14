"""Offline tests for the incremental sync.

Pinecone and the LLM are replaced by in-memory fakes; loading and chunking are real.
Each test gets its own source project and data folder (see conftest.py).
"""

from __future__ import annotations

import json

import pytest

from rag_with_llamaindex_project_2 import extraction, indexing, sync
from rag_with_llamaindex_project_2.config import DATA_DIR, PROJECT_DIR
from llama_index.core.embeddings import MockEmbedding

from rag_with_llamaindex_project_2.indexing import file_key
from rag_with_llamaindex_project_2.schema import ExtractedRule, FileExtraction
from rag_with_llamaindex_project_2.sources import list_source_files

FILES = {
    "CLAUDE.md": "# Claude\n\n## Rules\n\nUse Decimal for money.\n",
    "docs/claude/notes.md": "# Notes\n\n## Storage\n\nAtomic writes.\n",
    ".github/copilot-instructions.md": "# Copilot\n\n## Tests\n\nUse pytest.\n",
    "docs/copilot/changes.md": "# Changes\n\n## CSV\n\nAdded export.\n",
}


def write(rel: str, text: str) -> None:
    path = PROJECT_DIR / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture(autouse=True)
def project(tmp_path_factory):
    """Fresh source files and an empty data folder for every test."""
    for folder in (PROJECT_DIR, DATA_DIR):
        if folder.exists():
            for p in sorted(folder.rglob("*"), reverse=True):
                p.unlink() if p.is_file() else p.rmdir()
    for rel, text in FILES.items():
        write(rel, text)


class FakePinecone:
    """In-memory stand-in for the Pinecone Index client.

    Only the network is faked: the real PineconeVectorStore runs on top of it,
    so the ids it builds ("<ref_doc_id>#<node_id>") are the real ones.
    """

    def __init__(self, monkeypatch):
        self.vectors: dict[str, str] = {}  # id -> text
        self.upserted_files: list[str] = []
        monkeypatch.setattr(indexing, "get_pinecone_index", lambda: self)
        monkeypatch.setattr(
            indexing, "get_document_embed_model", lambda: MockEmbedding(embed_dim=8)
        )

    def upsert(self, vectors, namespace, **_):
        for v in vectors:
            self.vectors[v["id"]] = v["metadata"]["_node_content"]
        files = {json.loads(v["metadata"]["_node_content"])["metadata"]["file_path"] for v in vectors}
        self.upserted_files += sorted(files)

    def delete(self, namespace, ids=None, delete_all=False, **_):
        if delete_all:
            self.vectors.clear()
        for i in ids or []:
            self.vectors.pop(i, None)

    def describe_index_stats(self):
        class Stats:
            namespaces = {"test-never-used": None} if self.vectors else {}
        return Stats()

    def files(self) -> set[str]:
        keys = {file_key(f.rel): f.rel for f in list_source_files()}
        return {keys[i.split("#")[0]] for i in self.vectors if i.split("#")[0] in keys}


class FakeLLM:
    """One rule per file, whose text is the file's last line."""

    def __init__(self, monkeypatch):
        self.calls: list[str] = []
        monkeypatch.setattr(extraction, "get_extraction_llm", lambda: None)
        monkeypatch.setattr(extraction, "SECONDS_BETWEEN_CALLS", 0)
        monkeypatch.setattr(extraction, "extract_file", self.extract)

    def extract(self, _llm, f):
        self.calls.append(f.rel)
        last_line = f.path.read_text(encoding="utf-8").strip().splitlines()[-1]
        heading = [l for l in f.path.read_text(encoding="utf-8").splitlines() if l.startswith("## ")][0]
        return FileExtraction(
            rules=[ExtractedRule(rule=last_line, scope="code", section=heading[3:])]
        )


# ---------- diff ----------

def test_diff_files_detects_every_kind_of_change():
    files = list_source_files()
    known = {f.rel: f.hash for f in files}
    known["docs/claude/notes.md"] = "sha256:old"
    known["docs/claude/gone.md"] = "sha256:x"
    del known["CLAUDE.md"]

    diff = sync.diff_files(files, known)

    assert [f.rel for f in diff.added] == ["CLAUDE.md"]
    assert [f.rel for f in diff.modified] == ["docs/claude/notes.md"]
    assert diff.deleted == ["docs/claude/gone.md"]
    assert len(diff.unchanged) == 2


def test_missing_docs_folder_is_an_error_not_an_empty_project():
    (PROJECT_DIR / "docs/copilot/changes.md").unlink()
    (PROJECT_DIR / "docs/copilot").rmdir()
    with pytest.raises(FileNotFoundError):
        list_source_files()


# ---------- vector index ----------

def test_index_first_run_is_full_then_nothing_to_do(monkeypatch):
    pc = FakePinecone(monkeypatch)

    first = sync.sync_index()
    assert len(first.added) == 4
    assert pc.files() == set(FILES)
    manifest = sync.load_manifest()
    assert {i for f in manifest.files.values() for i in f.vector_ids} == set(pc.vectors)

    pc.upserted_files.clear()
    second = sync.sync_index()
    assert not second.has_changes
    assert pc.upserted_files == []  # no embedding calls for unchanged files


def test_index_only_touches_changed_files(monkeypatch):
    pc = FakePinecone(monkeypatch)
    sync.sync_index()
    pc.upserted_files.clear()

    write("docs/claude/notes.md", "# Notes\n\n## Storage\n\nWrites go through a temp file.\n")
    (PROJECT_DIR / "docs/copilot/changes.md").unlink()
    write("docs/claude/plan.md", "# Plan\n\n## Next\n\nAdd budgets.\n")

    diff = sync.sync_index()

    assert pc.upserted_files == ["docs/claude/plan.md", "docs/claude/notes.md"]
    assert diff.deleted == ["docs/copilot/changes.md"]
    assert pc.files() == {"CLAUDE.md", "docs/claude/notes.md", "docs/claude/plan.md",
                          ".github/copilot-instructions.md"}
    texts = " ".join(pc.vectors.values())
    assert "temp file" in texts and "Atomic writes" not in texts

    manifest = sync.load_manifest()
    assert set(manifest.files) == pc.files()
    assert {i for f in manifest.files.values() for i in f.vector_ids} == set(pc.vectors)


def test_index_shrinking_file_leaves_no_stale_chunks(monkeypatch):
    pc = FakePinecone(monkeypatch)
    long_text = "# Long\n\n" + "".join(f"## Part {i}\n\n{'word ' * 300}\n\n" for i in range(6))
    write("docs/claude/notes.md", long_text)
    sync.sync_index()
    before = len(sync.load_manifest().files["docs/claude/notes.md"].vector_ids)

    write("docs/claude/notes.md", "# Long\n\n## Part 0\n\nshort now\n")
    sync.sync_index()

    ids = sync.load_manifest().files["docs/claude/notes.md"].vector_ids
    assert before > len(ids)
    key = file_key("docs/claude/notes.md")
    assert [i for i in pc.vectors if i.startswith(key)] == ids


def test_index_rebuilds_when_settings_change(monkeypatch):
    pc = FakePinecone(monkeypatch)
    sync.sync_index()
    manifest = sync.load_manifest()
    manifest.namespace = "other-namespace"
    sync.save_manifest(manifest)
    pc.vectors["stale-id"] = "left over"

    diff = sync.sync_index()

    assert len(diff.added) == 4
    assert "stale-id" not in pc.vectors


def test_old_manifest_format_triggers_full_rebuild(monkeypatch):
    pc = FakePinecone(monkeypatch)
    (DATA_DIR / "index_manifest.json").write_text('{"files": {"x": {"node_ids": []}}}')
    pc.vectors["random-uuid#old"] = "left over"

    assert len(sync.sync_index().added) == 4
    assert "random-uuid#old" not in pc.vectors


def test_index_dry_run_changes_nothing(monkeypatch):
    pc = FakePinecone(monkeypatch)
    diff = sync.sync_index(dry_run=True)
    assert len(diff.added) == 4
    assert pc.vectors == {}
    assert sync.load_manifest() is None


# ---------- structured data ----------

def items_by_file() -> dict[str, list[tuple[str, str]]]:
    data = json.loads((DATA_DIR / "extracted.json").read_text(encoding="utf-8"))
    result: dict[str, list[tuple[str, str]]] = {}
    for item in data["items"]["rules"]:
        result.setdefault(item["source"]["file"], []).append((item["id"], item["rule"]))
    return result


def test_extraction_only_reextracts_changed_files_and_keeps_ids(monkeypatch):
    llm = FakeLLM(monkeypatch)
    sync.sync_extraction()
    assert len(llm.calls) == 4
    before = items_by_file()

    llm.calls.clear()
    write("CLAUDE.md", "# Claude\n\n## Rules\n\nNever use float.\n")
    (PROJECT_DIR / "docs/claude/notes.md").unlink()
    write("docs/copilot/new.md", "# New\n\n## Ideas\n\nAdd charts.\n")

    sync.sync_extraction()

    assert sorted(llm.calls) == ["CLAUDE.md", "docs/copilot/new.md"]
    after = items_by_file()
    assert "docs/claude/notes.md" not in after
    assert after["CLAUDE.md"][0][1] == "Never use float."
    # untouched files keep their ids; new items get new ids, never reused ones
    for rel in (".github/copilot-instructions.md", "docs/copilot/changes.md"):
        assert after[rel] == before[rel]
    old_ids = {i for items in before.values() for i, _ in items}
    assert after["CLAUDE.md"][0][0] not in old_ids
    assert after["docs/copilot/new.md"][0][0] not in old_ids

    kb = extraction.load_knowledge_base()
    paths = {sf.path for s in kb.sources for sf in s.files}
    assert paths == set(after)
    rule = next(r for r in kb.items.rules if r.source.file == "docs/copilot/new.md")
    assert rule.source.anchor == "Ideas" and rule.source.line_range == (3, 5)

    llm.calls.clear()
    assert not sync.sync_extraction().has_changes
    assert llm.calls == []


def test_extraction_failure_keeps_previous_items(monkeypatch):
    llm = FakeLLM(monkeypatch)
    sync.sync_extraction()
    before = items_by_file()

    write("CLAUDE.md", "# Claude\n\n## Rules\n\nChanged.\n")

    def boom(_llm, f):
        raise RuntimeError("LLM down")

    monkeypatch.setattr(extraction, "extract_file", boom)
    with pytest.raises(RuntimeError):
        sync.sync_extraction()

    assert items_by_file() == before  # old items kept, file still marked as old hash
    monkeypatch.setattr(extraction, "extract_file", llm.extract)
    assert [f.rel for f in sync.sync_extraction().modified] == ["CLAUDE.md"]
