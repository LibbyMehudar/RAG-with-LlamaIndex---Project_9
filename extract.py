"""Stage C: extract decisions / rules / warnings / changes into data/extracted.json."""

from rag_with_llamaindex_project_2.extraction import (
    EXTRACTED_FILE,
    build_knowledge_base,
    save_knowledge_base,
)

kb = build_knowledge_base()
save_knowledge_base(kb)

counts = {name: len(items) for name, items in kb.items}
print(f"Saved {sum(counts.values())} items to {EXTRACTED_FILE}: {counts}")
