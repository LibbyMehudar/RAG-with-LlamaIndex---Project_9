"""Shared configuration: env vars, models and the Pinecone vector store."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from netfree_unstrict_ssl import unstrict_ssl  # noqa: E402

unstrict_ssl()

from llama_index.core import VectorStoreIndex  # noqa: E402
from llama_index.embeddings.cohere import CohereEmbedding  # noqa: E402
from llama_index.llms.cohere import Cohere  # noqa: E402
from llama_index.vector_stores.pinecone import PineconeVectorStore  # noqa: E402
from pinecone import Pinecone  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[2]
# extracted.json and index_manifest.json live here
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
PROJECT_DIR = Path(
    os.getenv("SOURCE_PROJECT_DIR", r"C:\Libby School\AI Malka Brook\Project_2")
)
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "first")
PINECONE_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "project-2-docs")

EMBED_MODEL_NAME = "embed-multilingual-v3.0"
LLM_MODEL_NAME = os.getenv("COHERE_LLM_MODEL", "command-a-03-2025")
RERANK_MODEL_NAME = "rerank-v4.0-pro"  # best Hebrew scores in our tests

COHERE_API_KEY = os.environ["COHERE_API_KEY"]
PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]


@lru_cache
def get_llm() -> Cohere:
    return Cohere(api_key=COHERE_API_KEY, model=LLM_MODEL_NAME, temperature=0.1)


@lru_cache
def get_query_embed_model() -> CohereEmbedding:
    # input_type="search_query" for questions ("search_document" is used when indexing)
    return CohereEmbedding(
        api_key=COHERE_API_KEY,
        model_name=EMBED_MODEL_NAME,
        input_type="search_query",
    )


@lru_cache
def get_index() -> VectorStoreIndex:
    """Connect to the existing Pinecone index (built by prepare.py)."""
    pc = Pinecone(api_key=PINECONE_API_KEY)
    vector_store = PineconeVectorStore(
        pinecone_index=pc.Index(PINECONE_INDEX_NAME),
        namespace=PINECONE_NAMESPACE,
    )
    return VectorStoreIndex.from_vector_store(
        vector_store, embed_model=get_query_embed_model()
    )
