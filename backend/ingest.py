"""
Document ingestion pipeline:
1. Parse PDF/TXT
2. Split into overlapping chunks
3. Embed with sentence-transformers
4. Upsert into Endee vector index
"""

import os
import uuid
import logging
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from endee import Endee, Precision
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

ENDEE_BASE_URL = os.getenv("ENDEE_BASE_URL", "http://localhost:8080/api/v1")
ENDEE_AUTH_TOKEN = os.getenv("ENDEE_AUTH_TOKEN", "")
ENDEE_INDEX_NAME = os.getenv("ENDEE_INDEX_NAME", "documind_chunks")
EMBED_DIMENSION = int(os.getenv("EMBED_DIMENSION", "384"))

CHUNK_SIZE = 400       # characters
CHUNK_OVERLAP = 80     # characters

# Load embedding model once at module level
embed_model = SentenceTransformer("all-MiniLM-L6-v2")  # 384-dim, fast, offline


def _get_endee_index():
    """Connect to Endee and return the index, creating it if needed."""
    client = Endee(ENDEE_AUTH_TOKEN if ENDEE_AUTH_TOKEN else "")
    client.set_base_url(ENDEE_BASE_URL)

    existing = [idx["name"] for idx in client.list_indexes()]
    if ENDEE_INDEX_NAME not in existing:
        logger.info(f"Creating Endee index '{ENDEE_INDEX_NAME}'...")
        client.create_index(
            name=ENDEE_INDEX_NAME,
            dimension=EMBED_DIMENSION,
            space_type="cosine",
            precision=Precision.INT8,
        )
    return client.get_index(name=ENDEE_INDEX_NAME)


def _chunk_text(text: str) -> List[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end].strip())
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return [c for c in chunks if len(c) > 30]  # drop tiny tail chunks


def _extract_text(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from PDF or TXT."""
    if filename.lower().endswith(".pdf"):
        import io
        import PyPDF2
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        return file_bytes.decode("utf-8", errors="replace")


def ingest_document(file_bytes: bytes, filename: str) -> Dict:
    """Full ingestion pipeline. Returns doc_id and chunk count."""
    doc_id = str(uuid.uuid4())[:8]
    text = _extract_text(file_bytes, filename)
    chunks = _chunk_text(text)

    logger.info(f"Ingesting '{filename}' → {len(chunks)} chunks (doc_id={doc_id})")

    # Embed all chunks in one batch (fast)
    embeddings = embed_model.encode(chunks, batch_size=64, show_progress_bar=False)

    # Build Endee upsert payload
    vectors = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vectors.append({
            "id": f"{doc_id}_chunk_{i}",
            "vector": embedding.tolist(),
            "meta": {
                "text": chunk,
                "source_file": filename,
                "chunk_index": i,
                "doc_id": doc_id,
            },
            "filter": {
                "doc_id": doc_id,
            }
        })

    index = _get_endee_index()
    # Endee recommends batch upserts; we chunk into batches of 200
    batch_size = 200
    for i in range(0, len(vectors), batch_size):
        index.upsert(vectors[i : i + batch_size])

    logger.info(f"Upserted {len(vectors)} vectors into Endee index '{ENDEE_INDEX_NAME}'")
    return {"doc_id": doc_id, "chunks_indexed": len(vectors)}