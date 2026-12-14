"""Stage C: structured data extraction from the md files into data/extracted.json."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from cohere.errors import TooManyRequestsError
from llama_index.core import PromptTemplate
from llama_index.core.types import PydanticProgramMode
from llama_index.llms.cohere import Cohere

from .config import COHERE_API_KEY, DATA_DIR, LLM_MODEL_NAME
from .schema import (
    ITEM_TYPES,
    Change,
    Decision,
    FileExtraction,
    ItemType,
    KnowledgeBase,
    Rule,
    SourceFile,
    SourceRef,
    StoredItem,
    WarningItem,
)
from .sources import SourceFileInfo

EXTRACTED_FILE = DATA_DIR / "extracted.json"

SECONDS_BETWEEN_CALLS = 7  # Cohere trial key: 10 calls / minute

ID_PREFIX = {"decisions": "dec", "rules": "rule", "warnings": "warn", "changes": "chg"}
ITEM_CLASS = {"decisions": Decision, "rules": Rule, "warnings": WarningItem, "changes": Change}

EXTRACT_PROMPT = PromptTemplate(
    "You extract structured knowledge from a documentation file that the AI coding "
    "tool '{tool}' wrote for a Python CLI project (expense-tracker).\n"
    "File: {file}\n\n"
    "Extract every item of these types:\n"
    "- decisions: technical/design decisions that were made (and why).\n"
    "- rules: conventions and instructions that must be followed when changing the code.\n"
    "- warnings: sensitive areas, risks, known limitations, things not to break.\n"
    "- changes: important changes: features, commands, fields, files added/removed/modified.\n\n"
    "Guidelines:\n"
    "- Only what the file actually says; do not invent. An item may fit only one type.\n"
    "- Write text fields in the same language as the file.\n"
    "- 'section' must be copied exactly from a heading in the file.\n"
    "- Leave a list empty if the file has no items of that type.\n\n"
    "----- FILE START -----\n{content}\n----- FILE END -----\n"
)


def get_extraction_llm() -> Cohere:
    # JSON mode: Cohere function calling fails on nested lists of objects
    return Cohere(
        api_key=COHERE_API_KEY,
        model=LLM_MODEL_NAME,
        temperature=0,
        max_tokens=8000,
        pydantic_program_mode=PydanticProgramMode.LLM,
    )


def find_line_range(lines: list[str], section: str) -> tuple[int, int] | None:
    """1-based line range from the heading `section` to the line before the next heading."""
    wanted = section.strip().lstrip("#").strip().lower()
    headings = [i for i, line in enumerate(lines) if re.match(r"^#{1,6}\s", line)]
    for pos, i in enumerate(headings):
        if lines[i].lstrip("#").strip().lower() == wanted:
            end = headings[pos + 1] if pos + 1 < len(headings) else len(lines)
            return (i + 1, end)
    return None


def extract_file(llm: Cohere, f: SourceFileInfo) -> FileExtraction:
    content = f.path.read_text(encoding="utf-8")
    for attempt in range(3):
        try:
            return llm.structured_predict(
                FileExtraction, EXTRACT_PROMPT, tool=f.tool, file=f.rel, content=content
            )
        except TooManyRequestsError:
            print("  rate limit, waiting 60s...")
            time.sleep(60)
    raise RuntimeError(f"Extraction failed for {f.rel}")


def source_file_entry(f: SourceFileInfo) -> SourceFile:
    return SourceFile(
        path=f.rel,
        last_modified=f.modified.isoformat(timespec="seconds"),
        hash=f.hash,
    )


def extract_file_items(
    llm: Cohere, f: SourceFileInfo, new_id: Callable[[ItemType], str]
) -> list[tuple[ItemType, StoredItem]]:
    """One LLM call for one file -> stored items with id, source location and date.

    `new_id(item_type)` hands out the next free id, so ids of items from other
    files stay the same when only this file is re-extracted.
    """
    extracted = extract_file(llm, f)
    lines = f.path.read_text(encoding="utf-8").splitlines()
    result: list[tuple[ItemType, StoredItem]] = []
    for item_type in ITEM_TYPES:
        for item in getattr(extracted, item_type):
            data = item.model_dump(exclude={"section", "date", "tags"})
            stored = ITEM_CLASS[item_type](
                **data,
                id=new_id(item_type),
                source=SourceRef(
                    tool=f.tool,
                    file=f.rel,
                    anchor=item.section,
                    line_range=find_line_range(lines, item.section),
                ),
                observed_at=_valid_date(item.date) or f.modified.date().isoformat(),
                tags=[t.lower().strip() for t in item.tags],
            )
            result.append((item_type, stored))
    print("   " + ", ".join(f"{t}: {len(getattr(extracted, t))}" for t in ITEM_TYPES))
    return result


def make_id_allocator(kb: KnowledgeBase) -> Callable[[ItemType], str]:
    """Next free id per type, continuing after the highest id already in kb."""
    counters = {}
    for item_type in ITEM_TYPES:
        numbers = [int(i.id.rsplit("-", 1)[1]) for i in getattr(kb.items, item_type)]
        counters[item_type] = max(numbers, default=0)

    def new_id(item_type: ItemType) -> str:
        counters[item_type] += 1
        return f"{ID_PREFIX[item_type]}-{counters[item_type]:03d}"

    return new_id


def _valid_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return datetime.strptime(value.strip()[:10], "%Y-%m-%d").date().isoformat()
    except ValueError:
        return None


def save_knowledge_base(kb: KnowledgeBase, path: Path = EXTRACTED_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(kb.model_dump_json(indent=2), encoding="utf-8")


def load_knowledge_base(path: Path = EXTRACTED_FILE) -> KnowledgeBase:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: uv run extract.py")
    return KnowledgeBase.model_validate_json(path.read_text(encoding="utf-8"))
