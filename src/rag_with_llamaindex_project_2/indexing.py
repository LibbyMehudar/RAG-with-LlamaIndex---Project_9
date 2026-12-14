"""Stage A data preparation as functions: Loading -> Chunking -> Embedding -> Pinecone.

Used by prepare.py (full rebuild) and by sync.py (only the files that changed).
"""

from __future__ import annotations

import hashlib
from functools import lru_cache

from llama_index.core import SimpleDirectoryReader, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from .config import (
    COHERE_API_KEY,
    EMBED_MODEL_NAME,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
)
from .sources import SourceFileInfo

EMBED_DIM = 1024  # embed-multilingual-v3.0


# ---------- Loading ----------

def load_file(f: SourceFileInfo):
    return SimpleDirectoryReader(
        input_files=[str(f.path)],
        file_metadata=lambda _path: {
            "source_tool": f.tool,
            "file_name": f.path.name,
            "file_path": f.rel,
            "last_modified": f.modified.isoformat(timespec="seconds"),
        },
    ).load_data()


# ---------- Chunking ----------

def build_nodes(documents) -> list[BaseNode]:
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
    return SentenceSplitter(chunk_size=1024, chunk_overlap=100).get_nodes_from_documents(
        md_nodes
    )


def file_key(rel: str) -> str:
    """Stable, ASCII-only id for one file (Pinecone ids must be ASCII)."""
    return "f" + hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16]


def build_file_nodes(f: SourceFileInfo) -> list[BaseNode]:
    """Nodes of one file, with deterministic ids.

    The same file always gets the same ids, so re-indexing it overwrites its
    vectors instead of adding duplicates, even if an earlier run was interrupted.
    The document id is set too: chunks inherit it as ref_doc_id, and Pinecone
    stores every vector as "<ref_doc_id>#<node_id>" (see vector_id).
    """
    key = file_key(f.rel)
    documents = load_file(f)
    for j, doc in enumerate(documents):
        doc.id_ = key if len(documents) == 1 else f"{key}-d{j}"
    nodes = build_nodes(documents)
    for i, node in enumerate(nodes):
        node.id_ = f"{key}-{i:04d}"
    return nodes


def vector_id(node: BaseNode) -> str:
    """The id PineconeVectorStore.add gives the node's vector in Pinecone."""
    return f"{node.ref_doc_id}#{node.node_id}" if node.ref_doc_id else node.node_id


# ---------- Embedding + Pinecone ----------

@lru_cache
def get_document_embed_model() -> CohereEmbedding:
    # The docs are mostly in Hebrew, so a multilingual model is required.
    return CohereEmbedding(
        api_key=COHERE_API_KEY,
        model_name=EMBED_MODEL_NAME,
        input_type="search_document",
    )


@lru_cache
def get_pinecone_index():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    # Create the index on first run
    if not pc.has_index(PINECONE_INDEX_NAME):
        print(f"Creating Pinecone index '{PINECONE_INDEX_NAME}'...")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    return pc.Index(PINECONE_INDEX_NAME)


def get_vector_store() -> PineconeVectorStore:
    return PineconeVectorStore(
        pinecone_index=get_pinecone_index(), namespace=PINECONE_NAMESPACE
    )


def add_nodes(nodes: list[BaseNode]) -> list[str]:
    """Embed the nodes and upsert them into Pinecone through a VectorStoreIndex.

    Returns the vector ids as stored in Pinecone (what delete_nodes needs).
    """
    if not nodes:
        return []
    storage_context = StorageContext.from_defaults(vector_store=get_vector_store())
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=get_document_embed_model(),
        show_progress=False,
    )
    return [vector_id(n) for n in nodes]


def delete_nodes(vector_ids: list[str]) -> None:
    """Delete vectors by their Pinecone ids (as returned by add_nodes)."""
    if vector_ids:
        get_vector_store().delete_nodes(node_ids=vector_ids)


def clear_namespace() -> None:
    index = get_pinecone_index()
    if PINECONE_NAMESPACE in index.describe_index_stats().namespaces:
        index.delete(delete_all=True, namespace=PINECONE_NAMESPACE)


def count_vectors() -> int:
    ns = get_pinecone_index().describe_index_stats().namespaces.get(PINECONE_NAMESPACE)
    return ns.vector_count if ns else 0
