"""Keep the Pinecone index and extracted.json in sync with the md files.

The md files change while the AI tools work. Instead of rebuilding everything,
each run compares the sha256 hash of every file with the hash recorded the last
time it was processed, and only handles the difference:

    added     -> index / extract the file
    modified  -> replace the file's vectors / items
    deleted   -> remove the file's vectors / items
    unchanged -> nothing (no API calls)

Vector index: data/index_manifest.json records, per file, its hash and the ids
of its vectors in Pinecone, so they can be deleted by id (works on serverless
indexes too).

Structured data: extracted.json already records every file's hash in `sources`;
items of a file are found by `source.file`.

Both are saved after every file, so an interrupted run loses at most one file;
the next run sees its old hash and processes it again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from .config import (
    DATA_DIR,
    EMBED_MODEL_NAME,
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    PROJECT_DIR,
)
from .sources import SourceFileInfo, list_source_files

MANIFEST_FILE = DATA_DIR / "index_manifest.json"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------- Diff ----------

@dataclass
class Diff:
    added: list[SourceFileInfo] = field(default_factory=list)
    modified: list[SourceFileInfo] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)  # rel paths
    unchanged: list[str] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.modified or self.deleted)

    @property
    def to_process(self) -> list[SourceFileInfo]:
        return self.added + self.modified

    def summary(self) -> str:
        lines = [
            f"{len(self.added)} added, {len(self.modified)} modified, "
            f"{len(self.deleted)} deleted, {len(self.unchanged)} unchanged"
        ]
        lines += [f"  + {f.rel}" for f in self.added]
        lines += [f"  ~ {f.rel}" for f in self.modified]
        lines += [f"  - {rel}" for rel in self.deleted]
        return "\n".join(lines)


def diff_files(current: list[SourceFileInfo], known: dict[str, str]) -> Diff:
    """Compare the files on disk with `known` = {rel path: hash} from the last run."""
    diff = Diff()
    for f in current:
        old_hash = known.get(f.rel)
        if old_hash is None:
            diff.added.append(f)
        elif old_hash != f.hash:
            diff.modified.append(f)
        else:
            diff.unchanged.append(f.rel)
    on_disk = {f.rel for f in current}
    diff.deleted = sorted(rel for rel in known if rel not in on_disk)
    return diff


# ---------- Vector index ----------

class IndexedFile(BaseModel):
    tool: str
    hash: str
    last_modified: str
    vector_ids: list[str]  # as stored in Pinecone: "<file key>#<file key>-<chunk>"


class IndexManifest(BaseModel):
    """What is in the Pinecone namespace, file by file."""

    index_name: str
    namespace: str
    embed_model: str
    project_dir: str
    updated_at: str
    files: dict[str, IndexedFile] = Field(default_factory=dict)

    def matches_settings(self) -> bool:
        return (
            self.index_name == PINECONE_INDEX_NAME
            and self.namespace == PINECONE_NAMESPACE
            and self.embed_model == EMBED_MODEL_NAME
            and self.project_dir == PROJECT_DIR.as_posix()
        )


def new_manifest() -> IndexManifest:
    return IndexManifest(
        index_name=PINECONE_INDEX_NAME,
        namespace=PINECONE_NAMESPACE,
        embed_model=EMBED_MODEL_NAME,
        project_dir=PROJECT_DIR.as_posix(),
        updated_at=_now(),
    )


def load_manifest(path: Path = MANIFEST_FILE) -> IndexManifest | None:
    if not path.is_file():
        return None
    try:
        return IndexManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError:
        print("index: manifest has an old / broken format")
        return None


def save_manifest(manifest: IndexManifest, path: Path = MANIFEST_FILE) -> None:
    manifest.updated_at = _now()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def sync_index(
    files: list[SourceFileInfo] | None = None,
    full: bool = False,
    dry_run: bool = False,
) -> Diff:
    from . import indexing  # Pinecone / Cohere clients only when needed

    files = list_source_files() if files is None else files
    manifest = load_manifest()

    # Validation: without a manifest (or with other settings) we cannot know
    # what is in the namespace, so the only safe option is a full rebuild.
    if not full and manifest is None:
        print("index: no manifest yet -> full rebuild")
        full = True
    elif not full and not manifest.matches_settings():
        print("index: index / namespace / model / project changed -> full rebuild")
        full = True

    diff = diff_files(files, {} if full else {r: f.hash for r, f in manifest.files.items()})
    print(f"index: {diff.summary()}")
    if dry_run or not (diff.has_changes or full):
        return diff

    if full:
        indexing.clear_namespace()
        manifest = new_manifest()
        save_manifest(manifest)

    for rel in diff.deleted:
        indexing.delete_nodes(manifest.files[rel].vector_ids)
        del manifest.files[rel]
        save_manifest(manifest)
        print(f"  removed {rel}")

    for f in diff.to_process:
        nodes = indexing.build_file_nodes(f)
        new_ids = indexing.add_nodes(nodes)  # same ids as before are overwritten
        old = manifest.files.get(f.rel)
        if old:  # the file got shorter: drop the chunks that no longer exist
            indexing.delete_nodes([i for i in old.vector_ids if i not in set(new_ids)])
        manifest.files[f.rel] = IndexedFile(
            tool=f.tool,
            hash=f.hash,
            last_modified=f.modified.isoformat(timespec="seconds"),
            vector_ids=new_ids,
        )
        save_manifest(manifest)
        print(f"  indexed {f.rel}: {len(nodes)} nodes")

    return diff


# ---------- Structured data (extracted.json) ----------

def sync_extraction(
    files: list[SourceFileInfo] | None = None,
    full: bool = False,
    dry_run: bool = False,
) -> Diff:
    from .extraction import (
        SECONDS_BETWEEN_CALLS,
        extract_file_items,
        get_extraction_llm,
        load_knowledge_base,
        make_id_allocator,
        save_knowledge_base,
        source_file_entry,
    )
    from .schema import ITEM_TYPES, KnowledgeBase, Source

    files = list_source_files() if files is None else files
    root = PROJECT_DIR.as_posix()
    kb: KnowledgeBase | None = None
    if not full:
        try:
            kb = load_knowledge_base()
        except FileNotFoundError:
            print("extraction: no extracted.json yet -> full extraction")
    if kb is not None and any(s.root_path != root for s in kb.sources):
        print("extraction: project folder changed -> full extraction")
        kb = None
    full = kb is None

    known = {} if full else {sf.path: sf.hash for s in kb.sources for sf in s.files}
    diff = diff_files(files, known)
    print(f"extraction: {diff.summary()}")
    if dry_run or not (diff.has_changes or full):
        return diff

    if full:
        kb = KnowledgeBase(generated_at=_now())

    def forget(rel: str) -> None:
        """Remove a file's items and its entry in `sources`."""
        for item_type in ITEM_TYPES:
            items = getattr(kb.items, item_type)
            items[:] = [i for i in items if i.source.file != rel]
        for s in kb.sources:
            s.files = [sf for sf in s.files if sf.path != rel]
        kb.sources = [s for s in kb.sources if s.files]

    def save() -> None:
        kb.generated_at = _now()
        save_knowledge_base(kb)

    for rel in diff.deleted:
        forget(rel)
        save()
        print(f"  removed {rel}")

    llm = get_extraction_llm()
    new_id = make_id_allocator(kb)
    for n, f in enumerate(diff.to_process, 1):
        print(f"  [{n}/{len(diff.to_process)}] {f.tool}: {f.rel}")
        new_items = extract_file_items(llm, f, new_id)  # LLM first: on error kb is untouched
        forget(f.rel)
        for item_type, item in new_items:
            getattr(kb.items, item_type).append(item)
        source = next((s for s in kb.sources if s.tool == f.tool), None)
        if source is None:
            source = Source(tool=f.tool, root_path=root)
            kb.sources.append(source)
        source.files.append(source_file_entry(f))
        save()
        if n < len(diff.to_process):
            time.sleep(SECONDS_BETWEEN_CALLS)  # Cohere trial key: 10 calls / minute

    return diff


# ---------- Both ----------

def sync_all(
    full: bool = False,
    dry_run: bool = False,
    index: bool = True,
    extraction: bool = True,
) -> bool:
    """Sync the index and/or the structured data. Returns True if anything changed."""
    files = list_source_files()  # hashed once, used by both
    changed = False
    if index:
        changed |= sync_index(files, full=full, dry_run=dry_run).has_changes
    if extraction:
        changed |= sync_extraction(files, full=full, dry_run=dry_run).has_changes
    return changed
