"""Stage C: schema of the structured knowledge extracted from the md files.

Two layers:
- *Extracted* models: what the LLM fills in for one file.
- *Stored* models: the same item plus id, source location and observed_at,
  saved in data/extracted.json.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"

ItemType = Literal["decisions", "rules", "warnings", "changes"]
ITEM_TYPES: tuple[ItemType, ...] = ("decisions", "rules", "warnings", "changes")
Tool = Literal["claude", "copilot"]

_SECTION = "The exact text of the Markdown heading the item appears under (without '#')."
_DATE = (
    "YYYY-MM-DD if the heading, a parent heading or the text states a date for this "
    "item, otherwise null."
)
_TAGS = "2-4 short lowercase English topic tags, e.g. money, storage, cli, testing, csv."


# ---------- What the LLM extracts from one file ----------


class ExtractedDecision(BaseModel):
    """A technical or design decision that was made, with its reason."""

    title: str = Field(description="Short name of the decision.")
    summary: str = Field(description="What was decided and why, one or two sentences.")
    section: str = Field(description=_SECTION)
    date: str | None = Field(default=None, description=_DATE)
    tags: list[str] = Field(default_factory=list, description=_TAGS)


class ExtractedRule(BaseModel):
    """A rule, convention or instruction that must be followed when working on the code."""

    rule: str = Field(description="The rule itself, one sentence.")
    scope: str = Field(description="Area it applies to: code, tests, docs, cli, storage, git...")
    notes: str = Field(default="", description="Exceptions or details, may be empty.")
    section: str = Field(description=_SECTION)
    date: str | None = Field(default=None, description=_DATE)
    tags: list[str] = Field(default_factory=list, description=_TAGS)


class ExtractedWarning(BaseModel):
    """A sensitive area, known limitation, risk or 'do not touch' note."""

    area: str = Field(description="Component or topic, e.g. storage, ids, money, tests.")
    message: str = Field(description="The warning / limitation, one sentence.")
    severity: Literal["low", "medium", "high"] = Field(
        description="high = can lose data or break behavior; low = minor limitation."
    )
    section: str = Field(description=_SECTION)
    date: str | None = Field(default=None, description=_DATE)
    tags: list[str] = Field(default_factory=list, description=_TAGS)


class ExtractedChange(BaseModel):
    """An important change to the system: a feature, command, field or file added/removed/modified."""

    component: str = Field(description="What changed: module, command, field, file...")
    change_type: Literal["added", "removed", "modified"]
    description: str = Field(description="What changed, one sentence.")
    section: str = Field(description=_SECTION)
    date: str | None = Field(default=None, description=_DATE)
    tags: list[str] = Field(default_factory=list, description=_TAGS)


class FileExtraction(BaseModel):
    """All items found in one documentation file."""

    decisions: list[ExtractedDecision] = Field(default_factory=list)
    rules: list[ExtractedRule] = Field(default_factory=list)
    warnings: list[ExtractedWarning] = Field(default_factory=list)
    changes: list[ExtractedChange] = Field(default_factory=list)


# ---------- What is stored in data/extracted.json ----------


class SourceRef(BaseModel):
    tool: Tool
    file: str  # relative to the source project
    anchor: str  # Markdown heading
    line_range: tuple[int, int] | None = None


class StoredItem(BaseModel):
    id: str
    source: SourceRef
    observed_at: str  # ISO date: stated date, or the file's last-modified date
    tags: list[str] = Field(default_factory=list)


class Decision(StoredItem):
    title: str
    summary: str


class Rule(StoredItem):
    rule: str
    scope: str
    notes: str = ""


class WarningItem(StoredItem):
    area: str
    message: str
    severity: Literal["low", "medium", "high"]


class Change(StoredItem):
    component: str
    change_type: Literal["added", "removed", "modified"]
    description: str


class SourceFile(BaseModel):
    path: str
    last_modified: str
    hash: str


class Source(BaseModel):
    tool: Tool
    root_path: str
    files: list[SourceFile] = Field(default_factory=list)


class Items(BaseModel):
    decisions: list[Decision] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)
    warnings: list[WarningItem] = Field(default_factory=list)
    changes: list[Change] = Field(default_factory=list)


class KnowledgeBase(BaseModel):
    schema_version: str = SCHEMA_VERSION
    generated_at: str
    sources: list[Source] = Field(default_factory=list)
    items: Items = Field(default_factory=Items)
