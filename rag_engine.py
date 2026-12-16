"""Core RAG ingestion, retrieval, generation, and evaluation engine."""

from __future__ import annotations

import os
import re
import time
from functools import lru_cache
from typing import Any, Optional, Union

import chromadb
import pandas as pd
import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from sentence_transformers import SentenceTransformer

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - fallback for older LangChain releases
    from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
DEFAULT_COLLECTION_NAME = "rag_eval_collection"

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
        "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
        "her", "here", "his", "how", "i", "if", "in", "into", "is", "it", "its",
        "may", "might", "more", "most", "no", "not", "of", "on", "or", "our",
        "out", "she", "should", "so", "some", "such", "than", "that", "the",
        "their", "them", "then", "there", "these", "they", "this", "those",
        "to", "was", "we", "were", "what", "when", "where", "which", "who",
        "why", "will", "with", "would", "you", "your",
    }
)


@lru_cache(maxsize=2)
def _get_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the local sentence-transformers embedding model."""
    return SentenceTransformer(model_name)


@lru_cache(maxsize=2)
def _get_chroma_client(persist_dir: str = CHROMA_PERSIST_DIR) -> chromadb.PersistentClient:
    """Initialize and cache a persistent ChromaDB client."""
    os.makedirs(persist_dir, exist_ok=True)
    return chromadb.PersistentClient(path=persist_dir)


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens excluding common English stopwords."""
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = {tok for tok in raw_tokens if tok not in _STOPWORDS and len(tok) > 1}
    return filtered if filtered else set(raw_tokens)


def _split_sentences(text: str) -> list[str]:
    """Split text into cleaned non-empty sentences."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    return [s.strip() for s in sentences if s.strip()]


def check_ollama_status() -> dict[str, Any]:
    """Check whether the configured local Ollama server is reachable."""
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return {"available": True, "url": OLLAMA_URL, "model": OLLAMA_MODEL, "models": models}
        return {"available": False, "url": OLLAMA_URL, "model": OLLAMA_MODEL, "models": []}
    except requests.RequestException:
        return {"available": False, "url": OLLAMA_URL, "model": OLLAMA_MODEL, "models": []}


def list_collections() -> list[str]:
    """Return all ChromaDB collection names currently persisted."""
    client = _get_chroma_client()
    collections = client.list_collections()
    names: list[str] = []
    for col in collections:
        names.append(col.name if hasattr(col, "name") else str(col))
    return names


def ingest_document(
    pdf_path: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    reset_collection: bool = True,
) -> int:
    """Load a PDF, split it into chunks, embed locally, and store in ChromaDB.

    Returns the number of chunks stored.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    split_docs = [doc for doc in splitter.split_documents(documents) if doc.page_content.strip()]
    if not split_docs:
        return 0

    texts = [doc.page_content.strip() for doc in split_docs]
    model = _get_embedding_model()
    embeddings = model.encode(texts, normalize_embeddings=True).tolist()

    client = _get_chroma_client()
    if reset_collection:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    source_name = os.path.basename(pdf_path)
    ids = [f"{source_name}_chunk_{idx}" for idx in range(len(split_docs))]
    metadatas = [
        {
            "page": int(doc.metadata.get("page", 0)) + 1,
            "chunk_id": idx,
            "chunk_size": int(chunk_size),
            "chunk_overlap": int(chunk_overlap),
            "source": source_name,
        }
        for idx, doc in enumerate(split_docs)
    ]

    batch_size = 500
    for start in range(0, len(texts), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )

    return len(split_docs)


def _call_ollama(prompt: str, model_name: str = OLLAMA_MODEL) -> Optional[str]:
    """Query a local Ollama instance and return generated text, or None if unavailable."""
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=(2, 45),
        )
        if response.status_code == 200:
            text = response.json().get("response", "").strip()
            return text or None
    except requests.RequestException:
        return None
    return None


def _extractive_fallback(question: str, retrieved_chunks: list[dict[str, Any]]) -> str:
    """Return the most relevant sentence from retrieved chunks when Ollama is offline."""
    if not retrieved_chunks:
        return "No relevant context was found in the ingested document."

    question_tokens = _tokenize(question)
    best_sentence = ""
    best_score = -1.0

    for rank, chunk in enumerate(retrieved_chunks):
        sentences = _split_sentences(chunk.get("text", ""))
        similarity = float(chunk.get("similarity", 0.0))
        rank_bonus = max(0.0, 0.1 * (len(retrieved_chunks) - rank))

        for sentence in sentences:
            sent_tokens = _tokenize(sentence)
            overlap = (
                len(question_tokens & sent_tokens) / max(len(question_tokens), 1)
                if question_tokens
                else 0.0
            )
            score = overlap + (0.25 * similarity) + rank_bonus
            if score > best_score:
                best_score = score
                best_sentence = sentence

    if best_sentence:
        return best_sentence
    return retrieved_chunks[0].get("text", "").strip()


def query_rag(
    question: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = 3,
) -> tuple[str, list[dict[str, Any]], float]:
    """Retrieve top_k chunks for a question and generate an answer via Ollama or fallback.

    Returns (answer, retrieved_chunks, latency_ms).
    """
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    start_time = time.perf_counter()
    client = _get_chroma_client()

    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise ValueError(
            f"Collection '{collection_name}' does not exist. Please ingest a PDF document first."
        ) from exc

    doc_count = collection.count()
    if doc_count == 0:
        raise ValueError(
            f"Collection '{collection_name}' is empty. Please ingest a PDF document first."
        )

    model = _get_embedding_model()
    query_embedding = model.encode([question.strip()], normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, doc_count),
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved_chunks: list[dict[str, Any]] = []
    for idx, (doc_text, meta, dist) in enumerate(zip(documents, metadatas, distances)):
        meta = meta or {}
        dist_val = float(dist) if dist is not None else 1.0
        retrieved_chunks.append(
            {
                "chunk_id": meta.get("chunk_id", idx),
                "page": meta.get("page", 1),
                "source": meta.get("source", ""),
                "text": doc_text,
                "distance": round(dist_val, 4),
                "similarity": round(max(0.0, 1.0 - dist_val), 4),
            }
        )

    context_block = "\n\n".join(
        f"[Page {chunk['page']}, Chunk {chunk['chunk_id']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    )
    prompt = (
        "You are a precise assistant for a RAG evaluation lab. "
        "Answer the question using ONLY the provided context. "
        "If the context does not contain enough information, state that clearly.\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer:"
    )

    llm_answer = _call_ollama(prompt)
    if llm_answer is None:
        llm_answer = _extractive_fallback(question, retrieved_chunks)

    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    return llm_answer, retrieved_chunks, latency_ms


def _optional_ollama_judge(
    question: str, context_text: str, llm_answer: str
) -> Optional[float]:
    """Optionally score groundedness from 1 to 5 using local Ollama if available."""
    judge_prompt = (
        "Rate how grounded the Answer is in the Context on a scale from 1 to 5 "
        "(1 = completely hallucinated/unsupported, 5 = fully grounded in Context). "
        "Respond with ONLY a single number from 1 to 5.\n\n"
        f"Question: {question}\n"
        f"Context: {context_text[:2000]}\n"
        f"Answer: {llm_answer}\n"
        "Score:"
    )
    raw = _call_ollama(judge_prompt)
    if not raw:
        return None
    match = re.search(r"\b([1-5](?:\.\d+)?)\b", raw)
    if not match:
        return None
    return min(5.0, max(1.0, float(match.group(1))))


def evaluate_response(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    llm_answer: str,
    ground_truth: Optional[str] = None,
    use_llm_judge: bool = False,
) -> tuple[float, str]:
    """Compute a groundedness/hallucination score (1-5, 5 = best grounded) and explanation."""
    if not llm_answer or not llm_answer.strip():
        return 1.0, "Empty answer returned; cannot verify groundedness."
    if not retrieved_chunks:
        return 1.0, "No retrieved chunks provided; answer cannot be grounded in context."

    context_text = " ".join(chunk.get("text", "") for chunk in retrieved_chunks)
    answer_tokens = _tokenize(llm_answer)
    context_tokens = _tokenize(context_text)
    question_tokens = _tokenize(question)

    context_overlap = (
        len(answer_tokens & context_tokens) / len(answer_tokens)
        if answer_tokens
        else 0.0
    )
    answer_question_overlap = (
        len(answer_tokens & question_tokens) / len(question_tokens)
        if question_tokens
        else 0.0
    )
    context_question_overlap = (
        len(context_tokens & question_tokens) / len(question_tokens)
        if question_tokens
        else 0.0
    )

    context_lower = re.sub(r"\s+", " ", context_text.lower())
    answer_sentences = _split_sentences(llm_answer.lower())
    exact_span_bonus = (
        0.1
        if any(len(sent) > 15 and sent in context_lower for sent in answer_sentences)
        else 0.0
    )

    gt_overlap: Optional[float] = None
    if ground_truth and ground_truth.strip():
        gt_tokens = _tokenize(ground_truth)
        gt_overlap = (
            len(answer_tokens & gt_tokens) / len(gt_tokens) if gt_tokens else 0.0
        )
        combined = (
            0.50 * context_overlap
            + 0.20 * answer_question_overlap
            + 0.10 * context_question_overlap
            + 0.20 * gt_overlap
            + exact_span_bonus
        )
    else:
        combined = (
            0.65 * context_overlap
            + 0.20 * answer_question_overlap
            + 0.15 * context_question_overlap
            + exact_span_bonus
        )

    combined = min(1.0, max(0.0, combined))
    heuristic_score = round(1.0 + 4.0 * combined, 2)

    final_score = heuristic_score
    judge_note = ""
    if use_llm_judge:
        llm_score = _optional_ollama_judge(question, context_text, llm_answer)
        if llm_score is not None:
            final_score = round(0.6 * heuristic_score + 0.4 * llm_score, 2)
            judge_note = f", Ollama judge={llm_score:.1f}/5"

    explanation = (
        f"Context token overlap: {context_overlap * 100:.0f}%, "
        f"question key-term coverage: {answer_question_overlap * 100:.0f}%"
    )
    if gt_overlap is not None:
        explanation += f", ground-truth overlap: {gt_overlap * 100:.0f}%"
    explanation += judge_note + "."

    return final_score, explanation


def run_batch_evaluation(
    questions: list[Union[str, dict[str, str]]],
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = 512,
    top_k: int = 3,
    use_llm_judge: bool = False,
) -> pd.DataFrame:
    """Evaluate a batch of questions and return a Pandas DataFrame of metrics."""
    records: list[dict[str, Any]] = []

    for item in questions:
        if isinstance(item, dict):
            question_text = item.get("question", "")
            ground_truth = item.get("ground_truth")
        else:
            question_text = str(item)
            ground_truth = None

        answer, retrieved_chunks, latency_ms = query_rag(
            question=question_text,
            collection_name=collection_name,
            top_k=top_k,
        )
        score, explanation = evaluate_response(
            question=question_text,
            retrieved_chunks=retrieved_chunks,
            llm_answer=answer,
            ground_truth=ground_truth,
            use_llm_judge=use_llm_judge,
        )

        records.append(
            {
                "question": question_text,
                "answer": answer,
                "hallucination_score": score,
                "latency_ms": latency_ms,
                "num_chunks_retrieved": len(retrieved_chunks),
                "score_explanation": explanation,
                "chunk_size": chunk_size,
                "top_k": top_k,
            }
        )

    return pd.DataFrame(records)
