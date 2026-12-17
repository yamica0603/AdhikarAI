# AdhikaarAI — Cross-Lingual Indian Citizen & Legal Rights Navigator

**Built for the BharatGen Embeddathon 2026**

AdhikaarAI helps Indian citizens discover applicable statutory rights, Indian court precedents, and the exact grievance redressal forum in their own language — across **Hindi, Tamil, Marathi, Bengali, Telugu, Gujarati, Kannada, Malayalam, Punjabi, Hinglish, and English** — powered exclusively by **BharatGen Param 2 Embedding** (`param2-embedding`).

No LLMs, no external embedding models, and no re-rankers (`/v1/rerank`) are used anywhere in the pipeline. All retrieval, authority routing, and similar-case discovery operate through L2-normalized 2048-dimensional dense embeddings and dot-product similarity.

---

## Application Preview

![AdhikaarAI UI](UI1.png)

![AdhikaarAI UI - Authority Routing & Key Rights](UI-2.png)

---

## Key Capabilities

1. **Cross-Lingual Semantic Legal Search**: Query in any scheduled Indian language or Hinglish (`is_query=True` with retrieval instruction) against an English corpus of **450 legal records** (150 Indian statutory & legal Q&A records + 300 Indian court judgments, 100% sourced from Hugging Face) embedded as raw passages (`is_query=False`).
2. **Zero-LLM Authority Routing & Deterministic Ranking**: Routes every query via cosine similarity against 5 embedded Authority Anchors (`src/data/anchors.npy`), and when filtering is set to `All`, applies a deterministic metadata boost (`+0.06` for authority match, `+0.04` for statutory rules) while displaying raw cosine similarity on every card:
   - **Consumer Court** (DCDRC / NCDRC / e-Daakhil / Helpline 1915)
   - **RERA Housing** (State RERA Authority / REAT)
   - **Cyber Crime** (cybercrime.gov.in / Helpline 1930)
   - **Labor & Employment** (Labour Commissioner / Industrial Tribunal / POSH ICC)
   - **RTI & Civic** (PIO / CIC-SIC / CPGRAMS)
3. **Interactive Streamlit UI (`src/app.py`)**:
   - 6 one-click multilingual sample queries (Hindi, Tamil, Marathi, Bengali, Hinglish, English)
   - Recommended Forum/Authority tag + anchor confidence scores
   - Similarity confidence scores per result
   - **Find Similar Cases** button per result using pure in-memory item-to-item dot product

---

## Repository Structure

```text
adhikaar-ai/
├── .env.example
├── .gitignore
├── README.md
├── UI1.png
├── UI-2.png
├── requirements.txt
├── extra/
├── src/
│   ├── __init__.py
│   ├── embedder.py          # BharatGen Param 2 Embedding API client
│   ├── prepare_data.py      # Corpus builder (150 HF statutory Q&A + 300 HF court judgments)
│   ├── build_index.py       # Embeds records & 5 authority anchors into .npy indices
│   ├── app.py               # Streamlit application
│   └── data/
│       ├── records.json     # 450 combined legal records (100% Hugging Face)
│       ├── embeddings.npy   # (450, 2048) L2-normalized float32 vectors
│       ├── anchors.npy      # (5, 2048) L2-normalized authority anchor vectors
│       └── anchors_meta.json
└── evaluation/
    ├── test_queries.json    # 20 cross-lingual queries with ground-truth IDs & authorities
    ├── evaluate.py          # Computes Recall@1, Recall@3, MRR, Authority Acc, Latency
    └── results.md           # Generated evaluation report
```

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and set your BharatGen credentials:
```bash
cp .env.example .env
```
`.env` must define:
- `BHARATGEN_API_KEY`
- `BHARATGEN_API_URL` (e.g. `https://api-3cf4b59f.bharatgen.com/v1/embeddings`)
- *(Optional)* `HF_TOKEN` if accessing gated Hugging Face datasets (`Exploration-Lab/IL-TUR` or `opennyaiorg/InJudgements_dataset`). When `HF_TOKEN` is absent, `src/prepare_data.py` automatically falls back to the open Indian court judgment dataset `rishiai/indian-court-judgements-and-its-summaries`.

### 3. Prepare Data & Build Vector Index *(prebuilt artifacts are in `src/data/`)*
```bash
python -m src.prepare_data
python -m src.build_index
```

### 4. Launch the Streamlit App
```bash
streamlit run src/app.py
```

### 5. Run Cross-Lingual Evaluation
```bash
python -m evaluation.evaluate
```

---

## Dataset Credits

Every single record in `src/data/records.json` (450 records total) is sourced directly from public Hugging Face datasets — **zero synthetic or hand-written records are used**:

- **Indian Statutory & Legal Q&A Corpus (150 records)**: [`viber1/indian-law-dataset`](https://huggingface.co/datasets/viber1/indian-law-dataset) (balanced across Consumer Court, RERA Housing, Cyber Crime, Labor & Employment, and RTI & Civic via keyword tagging, with fallback support for `Exploration-Lab/IL-TUR` `lsi/statutes`).
- **Indian Court Judgments Corpus (300 records)**: [`rishiai/indian-court-judgements-and-its-summaries`](https://huggingface.co/datasets/rishiai/indian-court-judgements-and-its-summaries) (automatically selected via fallback when gated [`Exploration-Lab/IL-TUR`](https://huggingface.co/datasets/Exploration-Lab/IL-TUR) `lsi` or [`opennyaiorg/InJudgements_dataset`](https://huggingface.co/datasets/opennyaiorg/InJudgements_dataset) lack an authenticated `HF_TOKEN`).

---

## Evaluation Results Summary

Evaluated across **20 cross-lingual queries** spanning 11 Indian languages + Hinglish + English over the 450-record 100% Hugging Face index (see [`evaluation/results.md`](evaluation/results.md) for the full breakdown):

| Metric | Result |
| :--- | :--- |
| **Recall@1** | **100.0%** (20/20) |
| **Recall@3** | **100.0%** (20/20) |
| **MRR (Mean Reciprocal Rank)** | **1.0000** |
| **Authority Routing Accuracy** | **80.0%** (16/20) |
| **Mean Query Latency** | **2286.8 ms** |
| **Median (p50) Query Latency** | **1955.1 ms** |
| **p95 Query Latency** | **4427.0 ms** |

---

## Complete Model API Call Inventory

AdhikaarAI makes **only** embedding calls to **Param 2 Embedding (`param2-embedding`)** via `BHARATGEN_API_URL` (`/v1/embeddings`). Every model call in the repository is listed below:

| File | Function / Method | Endpoint | Model & Mode | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `src/embedder.py` | `Param2Embedder._post_batch` (called by `Param2Embedder.embed` & `embed_texts`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding` (`instruction` included iff `is_query=True`) | Core HTTP client executing batched embedding requests |
| `src/build_index.py` | `build_index` (`embedder.embed(record_texts, is_query=False, ...)`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding`, `is_query=False` | Offline indexing of the 450 legal records into `src/data/embeddings.npy` |
| `src/build_index.py` | `build_index` (`embedder.embed(anchor_texts, is_query=False, ...)`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding`, `is_query=False` | Offline embedding of the 5 Authority Routing anchors into `src/data/anchors.npy` |
| `src/app.py` | `embed_query_cached` (`_embedder.embed(query, is_query=True, ...)`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding`, `is_query=True` | Live embedding of the user's cross-lingual query (Find Similar Cases uses in-memory dot product with 0 API calls) |
| `evaluation/evaluate.py` | `run_evaluation` (`embedder.embed(item["query"], is_query=True, ...)`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding`, `is_query=True` | Evaluation embedding of the 20 test queries in `evaluation/test_queries.json` |
