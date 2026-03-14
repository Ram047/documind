"""
FastAPI backend for DocuMind.

Endpoints:
  POST /ingest   — Upload a PDF or TXT document
  POST /query    — Ask a question (RAG pipeline)
  GET  /health   — Liveness check
  GET  /indexes  — List Endee indexes
"""

import logging
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from models import IngestResponse, QueryRequest, QueryResponse, SourceChunk
from ingest import ingest_document
from retriever import retrieve
from generator import generate_answer
from endee import Endee

load_dotenv()
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="DocuMind API",
    description="RAG-powered document Q&A backed by Endee vector database",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ENDEE_BASE_URL = os.getenv("ENDEE_BASE_URL", "http://localhost:8080/api/v1")
ENDEE_AUTH_TOKEN = os.getenv("ENDEE_AUTH_TOKEN", "")


@app.get("/health")
def health():
    return {"status": "ok", "service": "DocuMind"}


@app.get("/indexes")
def list_indexes():
    """List all indexes currently in Endee."""
    client = Endee(ENDEE_AUTH_TOKEN if ENDEE_AUTH_TOKEN else "")
    client.set_base_url(ENDEE_BASE_URL)
    return {"indexes": client.list_indexes()}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    """
    Upload a PDF or TXT file. The document is chunked, embedded,
    and stored in Endee as dense vectors (cosine similarity, INT8 precision).
    """
    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")

    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:  # 10 MB guard
        raise HTTPException(status_code=400, detail="File too large. Max 10 MB.")

    result = ingest_document(contents, file.filename)
    return IngestResponse(
        status="success",
        chunks_indexed=result["chunks_indexed"],
        doc_id=result["doc_id"],
    )


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """
    Ask a question. Pipeline:
    1. Embed question → 384-dim vector
    2. Query Endee for top-k similar chunks (HNSW cosine search)
    3. Pass chunks + question to LLM for grounded answer
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    chunks = retrieve(req.question, top_k=req.top_k)
    answer = generate_answer(req.question, chunks)

    sources = [
        SourceChunk(
            chunk_id=c["chunk_id"],
            text=c["text"],
            similarity=c["similarity"],
            source_file=c["source_file"],
            chunk_index=c["chunk_index"],
        )
        for c in chunks
    ]

    return QueryResponse(answer=answer, sources=sources, question=req.question)