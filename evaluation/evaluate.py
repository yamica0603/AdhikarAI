"""Evaluate AdhikaarAI cross-lingual retrieval and authority routing."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.embedder import Param2Embedder

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "src" / "data"
EVAL_DIR = Path(__file__).resolve().parent

RECORDS_PATH = DATA_DIR / "records.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
ANCHORS_PATH = DATA_DIR / "anchors.npy"
ANCHORS_META_PATH = DATA_DIR / "anchors_meta.json"
QUERIES_PATH = EVAL_DIR / "test_queries.json"
RESULTS_PATH = EVAL_DIR / "results.md"


def run_evaluation() -> Dict[str, float]:
    """Run all cross-lingual evaluation queries and write evaluation/results.md."""
    with open(RECORDS_PATH, "r", encoding="utf-8") as f:
        records: List[Dict[str, str]] = json.load(f)
    with open(ANCHORS_META_PATH, "r", encoding="utf-8") as f:
        anchors_meta: List[Dict[str, str]] = json.load(f)
    with open(QUERIES_PATH, "r", encoding="utf-8") as f:
        queries: List[Dict[str, str]] = json.load(f)

    embeddings = np.load(EMBEDDINGS_PATH)
    anchors = np.load(ANCHORS_PATH)
    record_ids = [r["id"] for r in records]
    anchor_names = [a["name"] for a in anchors_meta]

    embedder = Param2Embedder()

    rows = []
    recall_1_hits = 0
    recall_3_hits = 0
    reciprocal_ranks: List[float] = []
    authority_hits = 0
    latencies_ms: List[float] = []

    for item in queries:
        t0 = time.perf_counter()
        q_vec = embedder.embed(item["query"], is_query=True, normalize=True)
        scores = np.einsum("ij,j->i", embeddings, q_vec)
        ranked_idx = np.argsort(-scores)
        anchor_scores = np.einsum("ij,j->i", anchors, q_vec)
        predicted_authority = anchor_names[int(np.argmax(anchor_scores))]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ranked_ids = [record_ids[i] for i in ranked_idx]
        expected_id = item["expected_id"]
        rank = ranked_ids.index(expected_id) + 1

        hit_1 = rank == 1
        hit_3 = rank <= 3
        auth_hit = predicted_authority == item["expected_authority"]

        recall_1_hits += int(hit_1)
        recall_3_hits += int(hit_3)
        reciprocal_ranks.append(1.0 / rank)
        authority_hits += int(auth_hit)

        top1_rec = records[int(ranked_idx[0])]
        rows.append(
            {
                "id": item["id"],
                "language": item["language"],
                "expected_id": expected_id,
                "top1_id": top1_rec["id"],
                "rank": rank,
                "top1_score": float(scores[ranked_idx[0]]),
                "expected_authority": item["expected_authority"],
                "predicted_authority": predicted_authority,
                "auth_hit": auth_hit,
                "latency_ms": elapsed_ms,
                "query": item["query"],
            }
        )

    n = len(queries)
    recall_at_1 = recall_1_hits / n
    recall_at_3 = recall_3_hits / n
    mrr = sum(reciprocal_ranks) / n
    auth_acc = authority_hits / n
    mean_latency = statistics.mean(latencies_ms)
    median_latency = statistics.median(latencies_ms)
    sorted_lat = sorted(latencies_ms)
    p95_latency = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]

    statute_count = sum(1 for r in records if r.get("record_type") == "statutory_rule")
    case_count = len(records) - statute_count

    lines = [
        "# AdhikaarAI Cross-Lingual Evaluation Results",
        "",
        f"- **Model**: `param2-embedding` (`BHARATGEN_API_URL`, `is_query=True` for queries, `is_query=False` for index & anchors)",
        f"- **Corpus Size**: {len(records)} records ({statute_count} statutory rules + {case_count} Indian court cases)",
        f"- **Test Queries**: {n} cross-lingual queries across Hindi, Tamil, Marathi, Bengali, Telugu, Gujarati, Kannada, Malayalam, Punjabi, Hinglish, and English",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Score |",
        "| :--- | :--- |",
        f"| **Recall@1** | **{recall_at_1:.1%}** ({recall_1_hits}/{n}) |",
        f"| **Recall@3** | **{recall_at_3:.1%}** ({recall_3_hits}/{n}) |",
        f"| **MRR (Mean Reciprocal Rank)** | **{mrr:.4f}** |",
        f"| **Authority Routing Accuracy** | **{auth_acc:.1%}** ({authority_hits}/{n}) |",
        f"| **Mean Query Latency** | **{mean_latency:.1f} ms** |",
        f"| **Median (p50) Latency** | **{median_latency:.1f} ms** |",
        f"| **p95 Latency** | **{p95_latency:.1f} ms** |",
        "",
        "## Per-Query Breakdown",
        "",
        "| ID | Language | Expected ID | Top-1 ID | Rank | Sim Score | Expected Authority | Routed Authority | Latency (ms) |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |",
    ]
    for r in rows:
        rank_badge = f"✅ {r['rank']}" if r["rank"] == 1 else (f"🟡 {r['rank']}" if r["rank"] <= 3 else f"❌ {r['rank']}")
        auth_badge = "✅" if r["auth_hit"] else "❌"
        lines.append(
            f"| {r['id']} | {r['language']} | `{r['expected_id']}` | `{r['top1_id']}` | "
            f"{rank_badge} | {r['top1_score']:.3f} | {r['expected_authority']} | "
            f"{auth_badge} {r['predicted_authority']} | {r['latency_ms']:.1f} |"
        )

    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[evaluate] Recall@1={recall_at_1:.1%} | Recall@3={recall_at_3:.1%} | "
        f"MRR={mrr:.4f} | AuthorityAcc={auth_acc:.1%} | MeanLatency={mean_latency:.1f}ms"
    )
    print(f"[evaluate] Wrote report to {RESULTS_PATH}")
    return {
        "recall_at_1": recall_at_1,
        "recall_at_3": recall_at_3,
        "mrr": mrr,
        "authority_accuracy": auth_acc,
        "mean_latency_ms": mean_latency,
    }


if __name__ == "__main__":
    run_evaluation()
