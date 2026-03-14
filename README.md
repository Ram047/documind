# 🧠 DocuMind — RAG-powered Document Q&A with Endee Vector Database

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)
![Endee](https://img.shields.io/badge/VectorDB-Endee-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📌 Project Overview & Problem Statement

Traditional keyword search fails when users ask natural language questions across large
document collections. A user asking *"What are the side effects of the drug?"* gets nothing
if the document says *"adverse reactions include..."* — the words don't match.

**DocuMind** solves this with semantic search + RAG (Retrieval-Augmented Generation):

1. Documents are chunked and encoded as dense vector embeddings.
2. These embeddings are stored in **Endee**, a high-performance vector database.
3. When a question arrives, Endee finds semantically similar chunks using HNSW cosine search.
4. Retrieved chunks are passed to an LLM to generate a grounded, cited answer.

---

## 🏗️ System Design & Technical Approach
```
User Question
      │
      ▼
┌─────────────────────────────────────┐
│         Streamlit Frontend          │  ← Upload UI + Chat interface
└──────────────┬──────────────────────┘
               │ REST API
               ▼
┌─────────────────────────────────────┐
│         FastAPI Backend             │
│  ┌────────────┐  ┌───────────────┐  │
│  │  /ingest   │  │    /query     │  │
│  │            │  │               │  │
│  │ Parse doc  │  │ Embed question│  │
│  │ Chunk text │  │      │        │  │
│  │ Embed chunks│  │      ▼       │  │
│  │      │     │  │   Endee HNSW │  │
│  │      ▼     │  │   top-k search│  │
│  │  Endee     │  │      │        │  │
│  │  upsert    │  │      ▼        │  │
│  └────────────┘  │  LLM generate │  │
│                  └───────────────┘  │
└─────────────────────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│    Endee Vector Database            │  ← HNSW index, cosine space, INT8
│    (Docker container on port 8080)  │
└─────────────────────────────────────┘
```

### Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| Embedding model | `all-MiniLM-L6-v2` (384-dim) | Fast, offline, good quality |
| Vector DB | Endee | High-performance HNSW, Python SDK, Docker-friendly |
| Index type | Cosine similarity, INT8 precision | Semantic similarity, memory-efficient |
| Chunk size | 400 chars, 80 overlap | Balances context richness and precision |
| LLM | OpenAI GPT-4o-mini (or extractive fallback) | Cheap, fast; fallback works offline |

---

## 🔍 How Endee is Used

Endee is the core vector storage and retrieval engine. Here's exactly how it integrates:

### 1. Index Creation (on first ingest)
```python
client.create_index(
    name="documind_chunks",
    dimension=384,       # matches all-MiniLM-L6-v2 output
    space_type="cosine", # semantic similarity metric
    precision=Precision.INT8  # memory-efficient quantization
)
```

### 2. Vector Upsert (during document ingestion)
Each document chunk becomes a vector record with metadata and filter fields:
```python
index.upsert([{
    "id": "abc123_chunk_0",
    "vector": [0.12, -0.03, ...],  # 384-dimensional embedding
    "meta": {
        "text": "The drug may cause nausea...",
        "source_file": "drug_trial.pdf",
        "chunk_index": 0,
        "doc_id": "abc123"
    },
    "filter": {"doc_id": "abc123"}  # enables per-doc filtering
}])
```

### 3. Semantic Query (on every user question)
Endee's HNSW index returns the top-k most similar chunks in milliseconds:
```python
results = index.query(
    vector=embed_model.encode([question])[0].tolist(),
    top_k=5,
    ef=128  # search quality parameter
)
```

### 4. Filtered Search (optional)
Users can scope queries to a specific document:
```python
results = index.query(
    vector=query_vec,
    top_k=5,
    filter=[{"doc_id": {"$eq": "abc123"}}]
)
```

---

## ⚙️ Setup & Execution Instructions

### Prerequisites
- Python 3.10+
- Docker + Docker Compose v2
- (Optional) OpenAI API key

### Option A — Docker Compose (Recommended, one command)
```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/documind
cd documind

# 2. Configure environment
cp .env.example .env
# Edit .env — add your OPENAI_API_KEY if you have one

# 3. Start everything (Endee + Backend + Frontend)
docker compose up -d

# 4. Open the app
# Frontend:  http://localhost:8501
# API docs:  http://localhost:8000/docs
# Endee UI:  http://localhost:8080
```

### Option B — Manual (Windows/Mac/Linux)
```bash
# Terminal 1 — Start Endee vector DB
mkdir endee && cd endee
# Create docker-compose.yml (see repo root) then:
docker compose up endee -d
cd ..

# Terminal 2 — Start FastAPI backend
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

pip install -r ../requirements.txt
cp ../.env.example ../.env   # edit .env with your keys

uvicorn main:app --reload --port 8000

# Terminal 3 — Start Streamlit frontend
cd frontend
streamlit run app.py
```

### Verify Setup
```bash
# Check Endee is running
curl http://localhost:8080/api/v1/index/list

# Check backend health
curl http://localhost:8000/health
```

---

## 🧪 Usage Walkthrough

1. Open **http://localhost:8501**
2. In the sidebar, upload a PDF or TXT file (e.g., a research paper or product manual)
3. Click **⬆️ Ingest Document** — wait for the green success message
4. In the chat box, type a natural language question
5. DocuMind returns an LLM-generated answer with source citations

---

## 📊 Performance Notes

- Embedding 1,000 chunks takes ~3–5 seconds on CPU
- Endee HNSW query latency is typically under 5ms for 100K vectors
- INT8 precision reduces memory by ~4x vs float32 with minimal accuracy loss

---

## 🗂️ Project Structure
```
documind/
├── backend/
│   ├── main.py          ← FastAPI routes (/ingest, /query, /health)
│   ├── ingest.py        ← Chunking + embedding + Endee upsert pipeline
│   ├── retriever.py     ← Endee semantic search
│   ├── generator.py     ← LLM answer generation (RAG)
│   └── models.py        ← Pydantic request/response schemas
├── frontend/
│   └── app.py           ← Streamlit chat UI
├── docker-compose.yml   ← Orchestrates Endee + backend + frontend
├── Dockerfile.backend
├── Dockerfile.frontend
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Vector Database | [Endee](https://github.com/endee-io/endee) |
| Embedding Model | sentence-transformers (`all-MiniLM-L6-v2`) |
| Backend API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| LLM | OpenAI GPT-4o-mini (or extractive fallback) |
| Containerization | Docker + Docker Compose |

---

## 🤝 Contributing

Pull requests welcome! Open an issue first to discuss major changes.

## 📄 License

MIT