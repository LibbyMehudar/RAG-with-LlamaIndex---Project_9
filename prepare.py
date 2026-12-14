"""Stage A: index the documentation of Project_2 (expense-tracker) into Pinecone.

Full rebuild: clears the namespace and indexes every md file.
For day-to-day updates use `uv run sync.py`, which only re-indexes changed files.

Sources (src/rag_with_llamaindex_project_2/sources.py):
- docs/claude/*.md   + CLAUDE.md                        -> source_tool = "claude"
- docs/copilot/*.md  + .github/copilot-instructions.md  -> source_tool = "copilot"

Pipeline (src/rag_with_llamaindex_project_2/indexing.py):
Loading (SimpleDirectoryReader) -> Chunking (MarkdownNodeParser + SentenceSplitter)
-> Embedding (Cohere embed-multilingual-v3.0) -> VectorStoreIndex -> Pinecone
"""

from rag_with_llamaindex_project_2.config import PINECONE_INDEX_NAME, PINECONE_NAMESPACE
from rag_with_llamaindex_project_2.indexing import count_vectors
from rag_with_llamaindex_project_2.sync import MANIFEST_FILE, sync_index

diff = sync_index(full=True)
print(
    f"Indexed {len(diff.added)} files into '{PINECONE_INDEX_NAME}' / "
    f"'{PINECONE_NAMESPACE}' ({count_vectors()} vectors). Manifest: {MANIFEST_FILE}"
)
