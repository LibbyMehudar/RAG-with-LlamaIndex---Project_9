"""Stage A: semantic question answering (Retrieve -> Postprocess -> Synthesize)."""

from __future__ import annotations

from llama_index.core import PromptTemplate, get_response_synthesizer
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.response_synthesizers import BaseSynthesizer, ResponseMode
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.postprocessor.cohere_rerank import CohereRerank

from .config import COHERE_API_KEY, RERANK_MODEL_NAME, get_index, get_llm

SIMILARITY_TOP_K = 10  # how many chunks to fetch from Pinecone
RERANK_TOP_N = 5  # how many chunks to keep after rerank
MIN_RELEVANCE = 0.1  # rerank score below this is dropped

QA_PROMPT = PromptTemplate(
    "You answer questions about the documentation that AI coding tools "
    "(Claude Code, GitHub Copilot) wrote for a software project.\n"
    "Use ONLY the context below. If the answer is not in the context, say so.\n"
    "Answer in the same language as the question. When relevant, mention which "
    "tool (claude / copilot) and which file the information came from.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Question: {query_str}\n"
    "Answer: "
)


def get_retriever(top_k: int = SIMILARITY_TOP_K) -> VectorIndexRetriever:
    return VectorIndexRetriever(index=get_index(), similarity_top_k=top_k)


def get_postprocessors() -> list:
    return [
        CohereRerank(
            api_key=COHERE_API_KEY, model=RERANK_MODEL_NAME, top_n=RERANK_TOP_N
        ),
        SimilarityPostprocessor(similarity_cutoff=MIN_RELEVANCE),
    ]


def get_synthesizer() -> BaseSynthesizer:
    return get_response_synthesizer(
        llm=get_llm(),
        response_mode=ResponseMode.COMPACT,
        text_qa_template=QA_PROMPT,
    )


def postprocess(nodes: list[NodeWithScore], question: str) -> list[NodeWithScore]:
    for pp in get_postprocessors():
        nodes = pp.postprocess_nodes(nodes, query_str=question)
    return nodes


def format_sources(nodes: list[NodeWithScore]) -> str:
    lines = []
    for n in nodes:
        md = n.node.metadata
        title = md.get("section_title") or ""
        lines.append(
            f"- [{md.get('source_tool', '?')}] {md.get('file_path', md.get('file_name', '?'))}"
            f"{' › ' + title if title else ''} (score {n.score or 0:.2f})"
        )
    return "\n".join(lines)


def answer(question: str) -> str:
    """Simple linear pipeline (MVP)."""
    nodes = get_retriever().retrieve(question)
    nodes = postprocess(nodes, question)
    if not nodes:
        return "לא נמצא מידע רלוונטי בתיעוד."
    response = get_synthesizer().synthesize(question, nodes=nodes)
    return f"{response}\n\n**מקורות:**\n{format_sources(nodes)}"
