from pydantic import BaseModel
from typing import Optional, List

class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    doc_id: str

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

class SourceChunk(BaseModel):
    chunk_id: str
    text: str
    similarity: float
    source_file: str
    chunk_index: int

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    question: str