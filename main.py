"""FastAPI backend for the RAG Evaluation Lab."""

from __future__ import annotations

import os
import tempfile
from typing import Any, Optional, Union

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from rag_engine import (
    DEFAULT_COLLECTION_NAME,
    check_ollama_status,
    evaluate_response,
    ingest_document,
    list_collections,
    query_rag,
    run_batch_evaluation,
)

app = FastAPI(
    title="RAG Evaluation Lab API",
    description="Local RAG ingestion, querying, and evaluation API.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    """Request payload for querying the RAG pipeline."""

    model_config = ConfigDict(extra="ignore")

    question: str = Field(..., min_length=1)
    collection_name: str = Field(default=DEFAULT_COLLECTION_NAME)
    top_k: int = Field(default=3, ge=1, le=20)
    ground_truth: Optional[str] = Field(default=None)


class EvaluateRequest(BaseModel):
    """Request payload for running batch evaluation."""

    model_config = ConfigDict(extra="ignore")

    questions: list[Union[str, dict[str, str]]] = Field(..., min_length=1)
    collection_name: str = Field(default=DEFAULT_COLLECTION_NAME)
    chunk_size: int = Field(default=512, ge=64)
    top_k: int = Field(default=3, ge=1, le=20)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness health check endpoint."""
    return {"status": "ok"}


@app.get("/status")
def system_status() -> dict[str, Any]:
    """Return local Ollama availability and persisted ChromaDB collections."""
    return {
        "ollama": check_ollama_status(),
        "collections": list_collections(),
    }


@app.post("/ingest")
async def ingest_endpoint(
    file: UploadFile = File(...),
    chunk_size: int = Form(512),
    chunk_overlap: int = Form(50),
    collection_name: str = Form(DEFAULT_COLLECTION_NAME),
) -> dict[str, Any]:
    """Ingest an uploaded PDF document into a ChromaDB collection."""
    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    temp_path: Optional[str] = None
    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(contents)
            temp_path = tmp_file.name

        num_chunks = ingest_document(
            pdf_path=temp_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            collection_name=collection_name,
        )
        if num_chunks == 0:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in the uploaded PDF (0 chunks stored).",
            )
        return {
            "status": "ingested",
            "filename": filename,
            "collection_name": collection_name,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "chunks_stored": num_chunks,
        }
    except ValueError as exc:
        available = list_collections()
        detail = str(exc)
        if available and "does not exist" in detail:
            detail = f"{detail} Available collections: {available}"
        raise HTTPException(status_code=400, detail=detail) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/query")
def query_endpoint(payload: QueryRequest) -> dict[str, Any]:
    """Run a RAG query and evaluate answer groundedness."""
    try:
        answer, retrieved_chunks, latency_ms = query_rag(
            question=payload.question,
            collection_name=payload.collection_name,
            top_k=payload.top_k,
        )
        score, explanation = evaluate_response(
            question=payload.question,
            retrieved_chunks=retrieved_chunks,
            llm_answer=answer,
            ground_truth=payload.ground_truth,
        )
        return {
            "question": payload.question,
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
            "latency_ms": latency_ms,
            "hallucination_score": score,
            "score_explanation": explanation,
        }
    except ValueError as exc:
        available = list_collections()
        detail = str(exc)
        if available and "does not exist" in detail:
            detail = f"{detail} Available collections: {available}"
        raise HTTPException(status_code=400, detail=detail) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc


@app.post("/evaluate")
def evaluate_endpoint(payload: EvaluateRequest) -> dict[str, Any]:
    """Run batch evaluation over a list of questions."""
    try:
        df = run_batch_evaluation(
            questions=payload.questions,
            collection_name=payload.collection_name,
            chunk_size=payload.chunk_size,
            top_k=payload.top_k,
        )
        records = df.to_dict(orient="records")
        avg_score = round(float(df["hallucination_score"].mean()), 2) if not df.empty else 0.0
        avg_latency = round(float(df["latency_ms"].mean()), 2) if not df.empty else 0.0
        return {
            "collection_name": payload.collection_name,
            "chunk_size": payload.chunk_size,
            "top_k": payload.top_k,
            "total_questions": len(records),
            "avg_hallucination_score": avg_score,
            "avg_latency_ms": avg_latency,
            "records": records,
        }
    except ValueError as exc:
        available = list_collections()
        detail = str(exc)
        if available and "does not exist" in detail:
            detail = f"{detail} Available collections: {available}"
        raise HTTPException(status_code=400, detail=detail) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc
