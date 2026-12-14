"""Which md files belong to which AI coding tool, and how to fingerprint them.

Shared by the vector index (indexing.py) and the structured extraction (extraction.py),
so both always see the same set of files.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import PROJECT_DIR

SOURCES: dict[str, dict[str, list[Path]]] = {
    "claude": {
        "dirs": [PROJECT_DIR / "docs" / "claude"],
        "files": [PROJECT_DIR / "CLAUDE.md"],
    },
    "copilot": {
        "dirs": [PROJECT_DIR / "docs" / "copilot"],
        "files": [PROJECT_DIR / ".github" / "copilot-instructions.md"],
    },
}


@dataclass(frozen=True)
class SourceFileInfo:
    tool: str
    path: Path
    rel: str  # path relative to PROJECT_DIR, with forward slashes
    hash: str  # "sha256:<hex>" of the file content
    modified: datetime  # last-modified time, local timezone


def describe_file(tool: str, path: Path) -> SourceFileInfo:
    return SourceFileInfo(
        tool=tool,
        path=path,
        rel=path.relative_to(PROJECT_DIR).as_posix(),
        hash="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
        modified=datetime.fromtimestamp(path.stat().st_mtime).astimezone(),
    )


def list_source_files() -> list[SourceFileInfo]:
    """All md files of all tools.

    A missing docs folder is an error, not "no files": otherwise a wrong
    SOURCE_PROJECT_DIR would look like every file was deleted, and a sync
    would wipe the index.
    """
    result = []
    for tool, src in SOURCES.items():
        files = [f for f in src["files"] if f.is_file()]
        for d in src["dirs"]:
            if not d.is_dir():
                raise FileNotFoundError(f"Docs folder not found: {d}")
            files.extend(sorted(d.glob("*.md")))
        result.extend(describe_file(tool, f) for f in files)
    if not result:
        raise FileNotFoundError(f"No md files found under {PROJECT_DIR}")
    return result
