"""Stage C: structured data extraction from the md files into data/extracted.json."""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime
from pathlib import Path

from cohere.errors import TooManyRequestsError
from llama_index.core import PromptTemplate
from llama_index.core.types import PydanticProgramMode
from llama_index.llms.cohere import Cohere

from .config import COHERE_API_KEY, LLM_MODEL_NAME, PROJECT_DIR, ROOT_DIR
from .schema import (
    ITEM_TYPES,
    Change,
    Decision,
    FileExtraction,
    KnowledgeBase,
    Rule,
    Source,
    SourceFile,
    SourceRef,
    WarningItem,
)

EXTRACTED_FILE = ROOT_DIR / "data" / "extracted.json"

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


def list_source_files() -> list[tuple[str, Path]]:
    result = []
    for tool, src in SOURCES.items():
        files = [f for f in src["files"] if f.is_file()]
        for d in src["dirs"]:
            files.extend(sorted(d.glob("*.md")))
        result.extend((tool, f) for f in files)
    return result


def find_line_range(lines: list[str], section: str) -> tuple[int, int] | None:
    """1-based line range from the heading `section` to the line before the next heading."""
    wanted = section.strip().lstrip("#").strip().lower()
    headings = [i for i, line in enumerate(lines) if re.match(r"^#{1,6}\s", line)]
    for pos, i in enumerate(headings):
        if lines[i].lstrip("#").strip().lower() == wanted:
            end = headings[pos + 1] if pos + 1 < len(headings) else len(lines)
            return (i + 1, end)
    return None


def extract_file(llm: Cohere, tool: str, path: Path) -> FileExtraction:
    content = path.read_text(encoding="utf-8")
    for attempt in range(3):
        try:
            return llm.structured_predict(
                FileExtraction,
                EXTRACT_PROMPT,
                tool=tool,
                file=str(path.relative_to(PROJECT_DIR)),
                content=content,
            )
        except TooManyRequestsError:
            print("  rate limit, waiting 60s...")
            time.sleep(60)
    raise RuntimeError(f"Extraction failed for {path}")


def build_knowledge_base() -> KnowledgeBase:
    llm = get_extraction_llm()
    kb = KnowledgeBase(generated_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    sources: dict[str, Source] = {}
    counters = {t: 0 for t in ITEM_TYPES}

    files = list_source_files()
    for n, (tool, path) in enumerate(files, 1):
        rel = str(path.relative_to(PROJECT_DIR)).replace("\\", "/")
        raw = path.read_bytes()
        modified = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
        source = sources.setdefault(
            tool, Source(tool=tool, root_path=str(PROJECT_DIR).replace("\\", "/"))
        )
        source.files.append(
            SourceFile(
                path=rel,
                last_modified=modified.isoformat(timespec="seconds"),
                hash="sha256:" + hashlib.sha256(raw).hexdigest(),
            )
        )

        print(f"[{n}/{len(files)}] {tool}: {rel}")
        extracted = extract_file(llm, tool, path)
        lines = raw.decode("utf-8").splitlines()

        for item_type in ITEM_TYPES:
            for item in getattr(extracted, item_type):
                counters[item_type] += 1
                data = item.model_dump(exclude={"section", "date", "tags"})
                stored = ITEM_CLASS[item_type](
                    **data,
                    id=f"{ID_PREFIX[item_type]}-{counters[item_type]:03d}",
                    source=SourceRef(
                        tool=tool,
                        file=rel,
                        anchor=item.section,
                        line_range=find_line_range(lines, item.section),
                    ),
                    observed_at=_valid_date(item.date) or modified.date().isoformat(),
                    tags=[t.lower().strip() for t in item.tags],
                )
                getattr(kb.items, item_type).append(stored)
        print("   " + ", ".join(f"{t}: {len(getattr(extracted, t))}" for t in ITEM_TYPES))

        if n < len(files):
            time.sleep(SECONDS_BETWEEN_CALLS)

    kb.sources = list(sources.values())
    return kb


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
