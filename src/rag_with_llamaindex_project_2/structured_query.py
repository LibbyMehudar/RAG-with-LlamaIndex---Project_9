"""Stage C: querying the structured knowledge base (data/extracted.json).

The LLM translates the question into a `StructuredQuery` (a filter over the schema),
the filter is executed in plain Python, and the LLM writes the final answer
from the matching items only.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Literal

from llama_index.core import PromptTemplate
from pydantic import BaseModel, Field, field_validator

from .extraction import get_extraction_llm, load_knowledge_base
from .schema import ITEM_TYPES, ItemType, KnowledgeBase, StoredItem, Tool


class StructuredQuery(BaseModel):
    """A filter over the extracted items. Empty fields mean 'no filter'."""

    item_types: list[ItemType] = Field(
        default_factory=list,
        description="Which item types to return. Empty = all types.",
    )
    tool: Tool | None = Field(
        default=None, description="Only items from this tool (claude / copilot)."
    )
    keywords: list[str] = Field(
        default_factory=list,
        description=(
            "Topic words to match in the item text. Give each topic in BOTH Hebrew and "
            "English (e.g. 'סכום', 'amount', 'Decimal'). Empty = all items of the types."
        ),
    )
    tags: list[str] = Field(
        default_factory=list,
        description="Lowercase English topic tags, e.g. money, storage, cli, testing, csv.",
    )
    since: str | None = Field(default=None, description="YYYY-MM-DD, inclusive.")
    until: str | None = Field(default=None, description="YYYY-MM-DD, inclusive.")
    severity: list[Literal["low", "medium", "high"]] = Field(
        default_factory=list, description="Only for warnings."
    )
    change_type: list[Literal["added", "removed", "modified"]] = Field(
        default_factory=list, description="Only for changes."
    )
    latest_only: bool = Field(
        default=False,
        description="True when the question asks for the current / most recent version.",
    )

    @field_validator(
        "item_types", "keywords", "tags", "severity", "change_type", mode="before"
    )
    @classmethod
    def _none_to_list(cls, value):
        # The LLM sometimes returns null instead of an empty list
        return [] if value is None else value


QUERY_PROMPT = PromptTemplate(
    "Translate the user's question into a filter over a knowledge base of items "
    "extracted from project documentation written by AI coding tools.\n"
    "Today is {today}.\n\n"
    "Item types:\n"
    "- decisions: technical/design decisions (title, summary)\n"
    "- rules: conventions/instructions to follow (rule, scope, notes)\n"
    "- warnings: sensitive areas, risks, limitations (area, message, severity low/medium/high)\n"
    "- changes: features/fields/files added, removed or modified (component, change_type, description)\n"
    "Every item has: tool (claude/copilot), file, observed_at (date), tags.\n\n"
    "Rules:\n"
    "- For 'list all X' questions, leave keywords and tags empty.\n"
    "- For a topic, give keywords in Hebrew and English plus matching tags.\n"
    "- Do NOT use keywords/tags that only restate the item type (e.g. 'sensitive', "
    "'risk', 'do not touch' for warnings; 'decision' for decisions; 'rule' for rules). "
    "Use keywords only for a real topic (money, CSV, tests, RTL...).\n"
    "- Set severity / change_type only if the question explicitly asks for them.\n"
    "- Convert relative times ('last week', 'this month') to since/until dates.\n\n"
    "Question: {question}\n"
)

ANSWER_PROMPT = PromptTemplate(
    "Answer the question using ONLY the items below, which were extracted from the "
    "documentation of the project. Each item has a type, id, tool, file and date.\n"
    "- If the question asks for a list, include every relevant item (do not skip any).\n"
    "- If the question asks for the current version, prefer the most recent observed_at.\n"
    "- Mention the tool and file for the items. Skip items that are not relevant.\n"
    "Answer in the same language as the question.\n\n"
    "Items ({count}):\n{items}\n\n"
    "Question: {question}\n"
    "Answer: "
)


async def generate_query(question: str) -> StructuredQuery:
    """LLM: question -> StructuredQuery (filter over the schema)."""
    return await get_extraction_llm().astructured_predict(
        StructuredQuery,
        QUERY_PROMPT,
        question=question,
        today=date.today().isoformat(),
    )


def _text_of(item: StoredItem) -> str:
    data = item.model_dump(exclude={"id", "source", "observed_at", "tags"})
    return " ".join(str(v) for v in data.values()) + " " + item.source.anchor


def run_query(q: StructuredQuery, kb: KnowledgeBase | None = None) -> list[dict]:
    """Execute the filter on the JSON data. Returns items as dicts, newest first."""
    kb = kb or load_knowledge_base()
    types = q.item_types or list(ITEM_TYPES)
    keywords = [k.casefold() for k in q.keywords if k.strip()]
    tags = {t.casefold() for t in q.tags if t.strip()}

    results: list[dict] = []
    for item_type in types:
        for item in getattr(kb.items, item_type):
            if q.tool and item.source.tool != q.tool:
                continue
            if q.since and item.observed_at < q.since:
                continue
            if q.until and item.observed_at > q.until:
                continue
            if q.severity and getattr(item, "severity", None) not in q.severity:
                continue
            if q.change_type and getattr(item, "change_type", None) not in q.change_type:
                continue
            if keywords or tags:
                text = _text_of(item).casefold()
                topic_hit = any(k in text for k in keywords) or bool(
                    tags & {t.casefold() for t in item.tags}
                )
                if not topic_hit:
                    continue
            results.append({"type": item_type, **item.model_dump()})

    results.sort(key=lambda r: r["observed_at"], reverse=True)
    if q.latest_only and results:
        newest = results[0]["observed_at"]
        results = [r for r in results if r["observed_at"] == newest]
    return results


def format_items_for_llm(items: list[dict]) -> str:
    return "\n".join(json.dumps(i, ensure_ascii=False) for i in items)


def format_item_sources(items: list[dict]) -> str:
    lines = []
    for i in items:
        src = i["source"]
        rng = src.get("line_range")
        where = f":{rng[0]}-{rng[1]}" if rng else ""
        lines.append(f"- `{i['id']}` [{src['tool']}] {src['file']}{where} ({i['observed_at']})")
    return "\n".join(lines)


async def answer_from_items(question: str, items: list[dict]) -> str:
    """LLM: write the final answer from the matching items only."""
    response = await get_extraction_llm().apredict(
        ANSWER_PROMPT,
        question=question,
        count=len(items),
        items=format_items_for_llm(items),
    )
    return response.strip()
