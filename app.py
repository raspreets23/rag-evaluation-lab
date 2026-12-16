"""Streamlit UI for the RAG Evaluation Lab."""

from __future__ import annotations

import os
import tempfile
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from rag_engine import (
    DEFAULT_COLLECTION_NAME,
    check_ollama_status,
    evaluate_response,
    ingest_document,
    list_collections,
    query_rag,
    run_batch_evaluation,
)

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

DEFAULT_BATCH_QUESTIONS = [
    "What is the main topic or purpose of this document?",
    "What key problem or challenge does the document address?",
    "What methods, architecture, or approach are described?",
    "What data, experiments, or examples are presented?",
    "What tools, technologies, or frameworks are mentioned?",
    "What are the primary findings or results?",
    "What limitations, risks, or constraints are discussed?",
    "What recommendations or future steps are proposed?",
    "Who is the target audience or who benefits from this work?",
    "What key terms or definitions are emphasized in the text?",
]

st.set_page_config(page_title="RAG Evaluation Lab", layout="wide")


def _backend_is_alive() -> bool:
    """Check if the FastAPI backend is reachable."""
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def _extract_error_detail(resp: requests.Response) -> str:
    """Extract a readable validation or error detail string from a FastAPI response."""
    try:
        payload = resp.json()
        if isinstance(payload, dict) and "detail" in payload:
            return f"HTTP {resp.status_code}: {payload['detail']}"
        return f"HTTP {resp.status_code}: {payload}"
    except ValueError:
        return f"HTTP {resp.status_code}: {resp.text}"


def _fetch_backend_status(use_api: bool) -> tuple[dict[str, Any], list[str]]:
    """Fetch Ollama status and existing collections from FastAPI or local engine."""
    if use_api:
        try:
            resp = requests.get(f"{API_BASE_URL}/status", timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("ollama", {}), data.get("collections", [])
        except requests.RequestException:
            pass
    return check_ollama_status(), list_collections()


def _ingest_via_api_or_local(
    uploaded_file: Any,
    chunk_size: int,
    chunk_overlap: int,
    collection_name: str,
    use_api: bool,
) -> dict[str, Any]:
    """Ingest PDF via FastAPI backend or local engine fallback."""
    if use_api:
        files = {
            "file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")
        }
        data = {
            "chunk_size": str(chunk_size),
            "chunk_overlap": str(chunk_overlap),
            "collection_name": collection_name,
        }
        resp = requests.post(f"{API_BASE_URL}/ingest", files=files, data=data, timeout=120)
        if resp.status_code != 200:
            raise RuntimeError(_extract_error_detail(resp))
        return resp.json()

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            temp_path = tmp_file.name
        chunks_stored = ingest_document(
            pdf_path=temp_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            collection_name=collection_name,
        )
        return {
            "status": "ingested",
            "filename": uploaded_file.name,
            "collection_name": collection_name,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunks_stored": chunks_stored,
        }
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def _query_via_api_or_local(
    question: str,
    collection_name: str,
    top_k: int,
    use_api: bool,
) -> dict[str, Any]:
    """Query RAG pipeline via FastAPI backend or local engine fallback."""
    if use_api:
        resp = requests.post(
            f"{API_BASE_URL}/query",
            json={
                "question": question,
                "collection_name": collection_name,
                "top_k": int(top_k),
            },
            timeout=60,
        )
        if resp.status_code != 200:
            raise RuntimeError(_extract_error_detail(resp))
        return resp.json()

    answer, retrieved_chunks, latency_ms = query_rag(
        question=question,
        collection_name=collection_name,
        top_k=top_k,
    )
    score, explanation = evaluate_response(
        question=question,
        retrieved_chunks=retrieved_chunks,
        llm_answer=answer,
    )
    return {
        "question": question,
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
        "latency_ms": latency_ms,
        "hallucination_score": score,
        "score_explanation": explanation,
    }


def _evaluate_via_api_or_local(
    questions: list[str],
    collection_name: str,
    chunk_size: int,
    top_k: int,
    use_api: bool,
) -> pd.DataFrame:
    """Run batch evaluation via FastAPI backend or local engine fallback."""
    if use_api:
        resp = requests.post(
            f"{API_BASE_URL}/evaluate",
            json={
                "questions": questions,
                "collection_name": collection_name,
                "chunk_size": int(chunk_size),
                "top_k": int(top_k),
            },
            timeout=300,
        )
        if resp.status_code != 200:
            raise RuntimeError(_extract_error_detail(resp))
        return pd.DataFrame(resp.json().get("records", []))

    return run_batch_evaluation(
        questions=questions,
        collection_name=collection_name,
        chunk_size=chunk_size,
        top_k=top_k,
    )


def _plot_batch_metrics(df: pd.DataFrame) -> plt.Figure:
    """Create a Matplotlib figure comparing groundedness scores and latency per question."""
    labels = [f"Q{i + 1}" for i in range(len(df))]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.bar(labels, df["hallucination_score"], color="#2563eb", edgecolor="#1e3a8a")
    ax1.set_ylim(0, 5.5)
    ax1.set_title("Groundedness Score per Question (1-5, higher is better)")
    ax1.set_xlabel("Question")
    ax1.set_ylabel("Score (1-5)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar(labels, df["latency_ms"], color="#059669", edgecolor="#065f46")
    ax2.set_title("Query Latency per Question (ms)")
    ax2.set_xlabel("Question")
    ax2.set_ylabel("Latency (ms)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    return fig


def main() -> None:
    """Render the Streamlit RAG Evaluation Lab interface."""
    if "active_collection" not in st.session_state:
        st.session_state["active_collection"] = DEFAULT_COLLECTION_NAME
    if "active_chunk_size" not in st.session_state:
        st.session_state["active_chunk_size"] = 512
    if "eval_history" not in st.session_state:
        st.session_state["eval_history"] = []

    st.title("RAG Evaluation Lab")
    st.caption(
        "Compare chunking and retrieval configurations locally with ChromaDB, "
        "sentence-transformers, and Ollama (with offline extractive fallback)."
    )

    api_connected = _backend_is_alive()
    ollama_info, available_collections = _fetch_backend_status(api_connected)
    if (
        st.session_state["active_collection"] not in available_collections
        and available_collections
    ):
        st.session_state["active_collection"] = available_collections[-1]

    with st.sidebar:
        st.header("Configuration")
        uploaded_file = st.file_uploader("Upload PDF Document", type=["pdf"])
        chunk_size = st.selectbox("Chunk Size", options=[256, 512, 1024], index=1)
        chunk_overlap = st.selectbox("Chunk Overlap", options=[0, 50, 100], index=1)
        top_k = st.selectbox("Top-K Chunks", options=[1, 3, 5], index=1)

        if chunk_overlap >= chunk_size:
            st.warning("Chunk overlap must be smaller than chunk size.")

        if st.button("Ingest Document", use_container_width=True, type="primary"):
            if uploaded_file is None:
                st.error("Please upload a PDF file first.")
            else:
                target_collection = f"rag_cs{chunk_size}_co{chunk_overlap}"
                with st.spinner("Chunking, embedding, and indexing PDF..."):
                    try:
                        res = _ingest_via_api_or_local(
                            uploaded_file=uploaded_file,
                            chunk_size=chunk_size,
                            chunk_overlap=chunk_overlap,
                            collection_name=target_collection,
                            use_api=api_connected,
                        )
                        st.session_state["active_collection"] = target_collection
                        st.session_state["active_chunk_size"] = chunk_size
                        st.success(
                            f"Stored {res['chunks_stored']} chunks into `{target_collection}`."
                        )
                    except Exception as exc:
                        st.error(f"Ingestion failed: {exc}")

        st.divider()
        st.subheader("System Status")
        st.write(
            f"**FastAPI Backend:** {'Connected' if api_connected else 'Offline (using local engine)'}"
        )
        st.write(
            f"**Ollama LLM:** {'Running (' + ollama_info.get('model', '') + ')' if ollama_info.get('available') else 'Offline (using extractive fallback)'}"
        )
        st.write(f"**Active Collection:** `{st.session_state['active_collection']}`")

    st.subheader("Single Question Query")
    question = st.text_input(
        "Enter a question about your uploaded PDF:",
        placeholder="e.g., What are the main conclusions of this document?",
    )

    if st.button("Ask", type="primary"):
        try:
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Retrieving context and generating answer..."):
                    result = _query_via_api_or_local(
                        question=question.strip(),
                        collection_name=st.session_state["active_collection"],
                        top_k=top_k,
                        use_api=api_connected,
                    )
                    st.markdown("#### Answer")
                    st.write(result["answer"])

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Groundedness Score (1-5)", f"{result['hallucination_score']} / 5")
                    col2.metric("Latency", f"{result['latency_ms']} ms")
                    col3.metric("Chunks Retrieved", len(result["retrieved_chunks"]))

                    st.caption(f"Evaluation note: {result['score_explanation']}")

                    with st.expander(
                        f"Retrieved Chunks ({len(result['retrieved_chunks'])})",
                        expanded=False,
                    ):
                        for idx, chunk in enumerate(result["retrieved_chunks"], start=1):
                            st.markdown(
                                f"**Chunk {idx}** | Page {chunk['page']} | "
                                f"Chunk ID: `{chunk['chunk_id']}` | "
                                f"Similarity: `{chunk['similarity']}`"
                            )
                            st.text(chunk["text"])
                            if idx < len(result["retrieved_chunks"]):
                                st.divider()
        except Exception as e:
            st.error(f"Error: {e}")

    st.divider()
    st.subheader("Batch Evaluation (10 Benchmark Questions)")

    if st.button("Run Batch Evaluation"):
        with st.spinner("Running 10-question evaluation suite..."):
            try:
                active_col = st.session_state["active_collection"]
                active_cs = st.session_state["active_chunk_size"]
                df = _evaluate_via_api_or_local(
                    questions=DEFAULT_BATCH_QUESTIONS,
                    collection_name=active_col,
                    chunk_size=active_cs,
                    top_k=top_k,
                    use_api=api_connected,
                )
                st.session_state["last_batch_df"] = df
                st.session_state["eval_history"].append(
                    {
                        "collection": active_col,
                        "chunk_size": active_cs,
                        "top_k": top_k,
                        "avg_score": round(float(df["hallucination_score"].mean()), 2),
                        "avg_latency_ms": round(float(df["latency_ms"].mean()), 2),
                    }
                )
            except Exception as exc:
                st.error(f"Batch evaluation failed: {exc}")

    if "last_batch_df" in st.session_state:
        df = st.session_state["last_batch_df"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Avg Groundedness Score", f"{df['hallucination_score'].mean():.2f} / 5")
        m2.metric("Avg Latency", f"{df['latency_ms'].mean():.2f} ms")
        m3.metric("Questions Evaluated", len(df))

        st.dataframe(df, use_container_width=True)
        fig = _plot_batch_metrics(df)
        st.pyplot(fig)
        plt.close(fig)

    if len(st.session_state["eval_history"]) > 1:
        st.subheader("Configuration Comparison History")
        st.dataframe(pd.DataFrame(st.session_state["eval_history"]), use_container_width=True)


if __name__ == "__main__":
    main()
