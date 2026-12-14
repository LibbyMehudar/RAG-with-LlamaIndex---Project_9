"""Stage C: extract decisions / rules / warnings / changes into data/extracted.json.

Full extraction of every md file. For day-to-day updates use `uv run sync.py`,
which only re-extracts changed files.
"""

from rag_with_llamaindex_project_2.extraction import EXTRACTED_FILE, load_knowledge_base
from rag_with_llamaindex_project_2.sync import sync_extraction

sync_extraction(full=True)

kb = load_knowledge_base()
counts = {name: len(items) for name, items in kb.items}
print(f"Saved {sum(counts.values())} items to {EXTRACTED_FILE}: {counts}")
