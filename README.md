# AdhikaarAI — Cross-Lingual Indian Citizen & Legal Rights Navigator

**Built for the BharatGen Embeddathon 2026** · **Live App:** [https://adhikaarai.streamlit.app/](https://adhikaarai.streamlit.app/)

AdhikaarAI helps Indian citizens discover applicable statutory rights, Indian court precedents, and the exact grievance redressal forum in their own language — across **Hindi, Tamil, Marathi, Bengali, Telugu, Gujarati, Kannada, Malayalam, Punjabi, Hinglish, and English** — powered exclusively by **BharatGen Param 2 Embedding** (`param2-embedding`).

No LLMs, no external embedding models, and no re-rankers (`/v1/rerank`) are used anywhere in the pipeline. All retrieval, authority routing, and similar-case discovery operate through L2-normalized 2048-dimensional dense embeddings and dot-product similarity.

---

## Application Preview

![AdhikaarAI UI](UI1.png)

![AdhikaarAI UI - Authority Routing & Key Rights](UI-2.png)

---

## Key Capabilities

- **Cross-Lingual Legal Search**: Query in Hindi, Tamil, Marathi, Bengali, Telugu, Gujarati, Kannada, Malayalam, Punjabi, Hinglish, or English (`is_query=True`) over 450 indexed Indian legal records (`is_query=False`).
- **Zero-LLM Authority Routing**: Routes queries via cosine similarity to 5 official redressal forums (**Consumer Court**, **RERA Housing**, **Cyber Crime**, **Labor & Employment**, **RTI & Civic**) with deterministic metadata ranking (`+0.06` authority match, `+0.04` statutory rule).
- **Multilingual Key Rights Card**: Pure-Python script detection automatically shows plain-language citizen rights in Hindi, Marathi, Tamil, Bengali, or English with a 2-way toggle.
- **Confidence Threshold Guardrail (`0.50`)**: Flags out-of-scope non-legal queries (`max_anchor_score < 0.48` & `top_record_similarity < 0.50`) using pure NumPy scores with an optional override toggle.
- **Interactive Neumorphism UI (`src/app.py`)**: Light/Night mode toggle, 6 one-click multilingual sample queries, and **Find Similar Cases** via in-memory item-to-item dot product.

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
    ├── test_queries.json    # 50 stratified cross-lingual queries with ground-truth IDs
    ├── evaluate.py          # Computes Recall@1, Recall@3, Recall@5, MRR, Authority Acc, Latency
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

## Datasets Used & Credits

All **450 records** in `src/data/records.json` come directly from public Hugging Face datasets (**zero synthetic or hand-written records**):

- **Indian Statutory & Legal Q&A (150 records)**: [`viber1/indian-law-dataset`](https://huggingface.co/datasets/viber1/indian-law-dataset) — 30 records per authority across Consumer Court, RERA Housing, Cyber Crime, Labor & Employment, and RTI & Civic.
- **Indian Court Judgments (300 records)**: [`rishiai/indian-court-judgements-and-its-summaries`](https://huggingface.co/datasets/rishiai/indian-court-judgements-and-its-summaries) — Supreme Court & High Court judgment summaries.
- **Primary / Fallback Support (`HF_TOKEN`)**: [`Exploration-Lab/IL-TUR`](https://huggingface.co/datasets/Exploration-Lab/IL-TUR) (`lsi` & `lsi/statutes` splits, credited as primary benchmark) and [`opennyaiorg/InJudgements_dataset`](https://huggingface.co/datasets/opennyaiorg/InJudgements_dataset) streaming, falling back automatically to the open datasets above when unauthenticated.
- **Multilingual Authority Metadata**: `src/data/anchors_meta.json` stores the 5 Authority Anchors, verified official portals (`consumerhelpline.gov.in`, `rera.mohua.gov.in`, `cybercrime.gov.in`, `labour.gov.in`, `rti.gov.in`), and plain-language `key_rights` (`en`, `hi`, `mr`, `ta`, `bn`).

---

## Evaluation Results Summary

Evaluated across **50 stratified cross-lingual queries** (11 Indian languages + Hinglish + English) against the 450-record index using raw `param2-embedding` cosine similarity (full per-query table in [`evaluation/results.md`](evaluation/results.md)):

- **Overall (50 Queries)**: **92.0% Recall@1** (46/50) · **100.0% Recall@3** (50/50) · **100.0% Recall@5** (50/50) · **0.9533 MRR** · **78.0% Authority Routing Accuracy** (39/50) · **1244.5 ms** median (p50) / **1307.4 ms** mean / **1932.8 ms** p95 latency.

| Metric | Overall (50 Queries) |
| :--- | :--- |
| **Recall@1** | **92.0%** (46/50) |
| **Recall@3** | **100.0%** (50/50) |
| **Recall@5** | **100.0%** (50/50) |
| **MRR (Mean Reciprocal Rank)** | **0.9533** |
| **Authority Routing Accuracy** | **78.0%** (39/50) |
| **Mean / p50 / p95 Latency** | **1307.4 ms / 1244.5 ms / 1932.8 ms** |

### Tier-by-Tier Breakdown

| Tier | Queries | Recall@1 | Recall@3 | Recall@5 | MRR | Authority Acc | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1: Standard | 20 | 100.0% (20/20) | 100.0% (20/20) | 100.0% (20/20) | 1.0000 | 80.0% (16/20) | 1221.8 |
| Tier 2: Noisy/Colloquial | 15 | 86.7% (13/15) | 100.0% (15/15) | 100.0% (15/15) | 0.9222 | 80.0% (12/15) | 1292.5 |
| Tier 3: Court Precedents | 15 | 86.7% (13/15) | 100.0% (15/15) | 100.0% (15/15) | 0.9222 | 73.3% (11/15) | 1436.3 |

---

## Complete Model API Call Inventory

AdhikaarAI makes **only** embedding calls to **Param 2 Embedding (`param2-embedding`)** via `BHARATGEN_API_URL` (`/v1/embeddings`). Every model call in the repository is listed below:

| File | Function / Method | Endpoint | Model & Mode | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `src/embedder.py` | `Param2Embedder._post_batch` (called by `Param2Embedder.embed` & `embed_texts`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding` (`instruction` included iff `is_query=True`) | Core HTTP client executing batched embedding requests |
| `src/build_index.py` | `build_index` (`embedder.embed(record_texts, is_query=False, ...)`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding`, `is_query=False` | Offline indexing of the 450 legal records into `src/data/embeddings.npy` |
| `src/build_index.py` | `build_index` (`embedder.embed(anchor_texts, is_query=False, ...)`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding`, `is_query=False` | Offline embedding of the 5 Authority Routing anchors into `src/data/anchors.npy` |
| `src/app.py` | `embed_query_cached` (`_embedder.embed(query, is_query=True, ...)`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding`, `is_query=True` | Live embedding of the user's cross-lingual query (Find Similar Cases uses in-memory dot product with 0 API calls) |
| `evaluation/evaluate.py` | `run_evaluation` (`embedder.embed(item["query"], is_query=True, ...)`) | `POST $BHARATGEN_API_URL` (`/v1/embeddings`) | `param2-embedding`, `is_query=True` | Evaluation embedding of the 50 test queries in `evaluation/test_queries.json` |
