"""Index the documentation of Project_2 (expense-tracker) into Pinecone.

Sources:
- docs/claude/*.md   + CLAUDE.md                        -> source_tool = "claude"
- docs/copilot/*.md  + .github/copilot-instructions.md  -> source_tool = "copilot"
"""

import os
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
from netfree_unstrict_ssl import unstrict_ssl

unstrict_ssl()

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

PROJECT_DIR = Path(
    os.getenv("SOURCE_PROJECT_DIR", r"C:\Libby School\AI Malka Brook\Project_2")
)
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "first")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "project-2-docs")

# Which files belong to which tool
SOURCES = {
    "claude": {
        "dirs": [PROJECT_DIR / "docs" / "claude"],
        "files": [PROJECT_DIR / "CLAUDE.md"],
    },
    "copilot": {
        "dirs": [PROJECT_DIR / "docs" / "copilot"],
        "files": [PROJECT_DIR / ".github" / "copilot-instructions.md"],
    },
}


# Loading

def load_documents():
    documents = []
    for tool, src in SOURCES.items():
        files = [f for f in src["files"] if f.is_file()]
        for d in src["dirs"]:
            if not d.is_dir():
                raise FileNotFoundError(f"Docs folder not found: {d}")
            files.extend(sorted(d.glob("*.md")))

        docs = SimpleDirectoryReader(
            input_files=[str(f) for f in files],
            file_metadata=lambda path, tool=tool: {
                "source_tool": tool,
                "file_name": Path(path).name,
                "file_path": str(Path(path).relative_to(PROJECT_DIR)),
                "last_modified": datetime.fromtimestamp(
                    Path(path).stat().st_mtime
                ).isoformat(timespec="seconds"),
            },
        ).load_data()
        print(f"{tool}: {len(docs)} documents")
        documents.extend(docs)
    return documents


documents = load_documents()
print(f"Total documents: {len(documents)}")

# Chunking
# 1. Split by Markdown headers: each section becomes a node
md_nodes = MarkdownNodeParser().get_nodes_from_documents(documents)

# 2. Keep the section title in the metadata
for node in md_nodes:
    text = node.get_content()
    first_line = text.splitlines()[0] if text else ""
    node.metadata["section_title"] = (
        first_line.lstrip("#").strip() if first_line.startswith("#") else ""
    )

# 3. Split sections that are still too long
node_parser = SentenceSplitter(chunk_size=1024, chunk_overlap=100)
nodes = node_parser.get_nodes_from_documents(md_nodes)
print(f"Total nodes: {len(nodes)}")

# Embedding
# The docs are mostly in Hebrew, so a multilingual model is required.
# embed-multilingual-v3.0 has 1024 dimensions, like embed-english-v3.0.

COHERE_API_KEY = os.environ["COHERE_API_KEY"]

embed_model = CohereEmbedding(
    api_key=COHERE_API_KEY,
    model_name="embed-multilingual-v3.0",
    input_type="search_document",
)

# Indexing and saving

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]

pc = Pinecone(api_key=PINECONE_API_KEY)

# Create the index on first run (1024 = embed-multilingual-v3.0 dimension)
if not pc.has_index(PINECONE_INDEX_NAME):
    print(f"Creating Pinecone index '{PINECONE_INDEX_NAME}'...")
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=1024,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

pinecone_index = pc.Index(PINECONE_INDEX_NAME)
pinecone_vector_store = PineconeVectorStore(
    pinecone_index=pinecone_index, namespace=PINECONE_NAMESPACE
)
# Delete old vectors so a re-run does not create duplicates
if PINECONE_NAMESPACE in pinecone_index.describe_index_stats().namespaces:
    pinecone_index.delete(delete_all=True, namespace=PINECONE_NAMESPACE)
storage_context = StorageContext.from_defaults(vector_store=pinecone_vector_store)
index = VectorStoreIndex(
    nodes,
    storage_context=storage_context,
    embed_model=embed_model,
    show_progress=True,
)

print(f"Indexed {len(nodes)} nodes into '{PINECONE_INDEX_NAME}' / '{PINECONE_NAMESPACE}'")
