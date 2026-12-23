# RAG Evaluation Lab

A 100% free, local-first MVP for benchmarking **Retrieval-Augmented Generation (RAG)** configurations on PDF documents. Compare chunk sizes, chunk overlaps, and `top_k` retrieval settings while tracking groundedness/hallucination scores, query latency, and retrieved chunk evidence.

🔗 **[Live Demo (Streamlit)](https://rag-evaluation-lab-e5txn83kxulietgdwaneyw.streamlit.app/)**  
⚙️ **[Backend API (Render)](https://rag-evaluation-api.onrender.com/)**

> **Live Deployment:** The Streamlit UI is hosted on **Streamlit Cloud**, and the FastAPI backend is hosted on **Render**.

---

## Project Structure

```text
rag-evaluation-lab/
├── .env.example        # Environment configuration template
├── requirements.txt    # Python dependencies
├── rag_engine.py       # PDF ingestion, ChromaDB indexing, Ollama/extractive RAG, and evaluator
├── main.py             # FastAPI backend (/health, /status, /ingest, /query, /evaluate)
├── app.py              # Streamlit UI for interactive queries and batch evaluation charts
└── README.md           # Project documentation
```

*(Runtime directories such as `chroma_db/` are created automatically when documents are ingested.)*

---

## Architecture

```text
+--------------------+         HTTP (JSON / Multipart)         +--------------------+
|   Streamlit UI     |  ------------------------------------>  |   FastAPI Backend  |
|     (app.py)       |  <------------------------------------  |     (main.py)      |
+--------------------+                                         +--------------------+
         |                                                                |
         | (Falls back to direct local calls if FastAPI is offline)       |
         +-------------------------------+--------------------------------+
                                         |
                                         v
                        +---------------------------------+
                        |           RAG Engine            |
                        |         (rag_engine.py)         |
                        +---------------------------------+
                          |              |              |
                          v              v              v
                  +--------------+ +-----------+ +--------------------+
                  | PyPDFLoader  | | ChromaDB  | | Ollama Local LLM   |
                  | + Recursive  | | + MiniLM  | | (llama3 / mistral) |
                  | TextSplitter | | Embeddings| |   OR Extractive    |
                  +--------------+ +-----------+ | Sentence Fallback  |
                                                 +--------------------+
```

---

## Setup Instructions

### 1. Create a Virtual Environment and Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables (Optional)

Copy `.env.example` to `.env` if you want to customize settings:

```powershell
Copy-Item .env.example .env
```

Default values in `.env.example`:
- `OLLAMA_URL=http://localhost:11434`
- `OLLAMA_MODEL=llama3`
- `EMBEDDING_MODEL=all-MiniLM-L6-v2`

---

## Running the Application

Open two terminals in the project directory (with the virtual environment activated in both):

**Terminal 1 — Start the FastAPI Backend:**
```bash
uvicorn main:app --reload
```
API docs will be available at `http://localhost:8000/docs`.

**Terminal 2 — Start the Streamlit UI:**
```bash
streamlit run app.py
```
The dashboard will open in your browser at `http://localhost:8501`.

---

## Docker Deployment

Build and start both the FastAPI backend and Streamlit frontend using Docker Compose:

```bash
docker-compose up --build
```

- **Frontend (Streamlit UI):** `http://localhost:8501`
- **Backend (FastAPI Docs):** `http://localhost:8000/docs`
- **Persistence:** ChromaDB vector data persists on the host via the `./chroma_db` volume mount (`./chroma_db:/app/chroma_db`).
- **Host Ollama Access:** On Windows, `host.docker.internal` allows the backend container (`OLLAMA_URL=http://host.docker.internal:11434`) to reach an Ollama instance running on the host machine.

---

## Installing and Running Ollama (Optional)

The system works **completely offline** without Ollama. However, if you want full generative LLM answers instead of the extractive sentence fallback:

1. Download and install Ollama from [https://ollama.com](https://ollama.com).
2. Pull a local model (e.g., `llama3` or `mistral`):
   ```bash
   ollama pull llama3
   ```
3. Ensure the Ollama service is running (`ollama serve`, usually started automatically on Windows/macOS).
4. Set `OLLAMA_MODEL=llama3` (or `mistral`) in `.env`.

> **Offline Guarantee:** All embeddings run locally using `sentence-transformers` (`all-MiniLM-L6-v2`), vectors are stored locally in `ChromaDB` (`./chroma_db`), and if Ollama is not running or unreachable, `query_rag` automatically falls back to an offline extractive answer returning the most relevant sentence from the retrieved PDF chunks. (Note: the first run of `all-MiniLM-L6-v2` downloads the open-source Hugging Face weights once and caches them locally.)

---

## Screenshots

### Single Question Query
![Single Question Query](query.png)

### Batch Evaluation
![Batch Evaluation](batch.png)

---

## Evaluation Methodology

1. **Retrieval & Latency Metrics (`query_rag`):**
   - Measures end-to-end query latency (`latency_ms`) covering query embedding, ChromaDB cosine similarity search (`top_k`), and answer generation/extraction.
   - Records `num_chunks_retrieved` and per-chunk page numbers, chunk IDs, and cosine similarity scores.

2. **Groundedness / Hallucination Score (`evaluate_response`, 1–5 scale):**
   - **5.0** = strongly grounded in retrieved context (minimal hallucination); **1.0** = ungrounded / unsupported.
   - Computed deterministically offline using:
     - **Context Token Overlap:** Share of non-stopword answer tokens present in the retrieved chunks.
     - **Question Key-Term Coverage:** Alignment of question keywords across the answer and retrieved context.
     - **Exact Span Grounding Bonus:** Bonus when an answer sentence appears verbatim in retrieved text.
     - **Optional Ground-Truth Overlap:** When reference `ground_truth` is supplied, factors in recall against ground-truth tokens.
   - Optionally blends in a local Ollama judge score when `use_llm_judge=True`, always falling back cleanly to the deterministic heuristic when offline.

3. **Batch Evaluation (`run_batch_evaluation`):**
   - Evaluates 10 benchmark questions across your selected `chunk_size`, `chunk_overlap`, and `top_k`, outputting a Pandas DataFrame and Matplotlib bar charts comparing groundedness scores and latency per question.
