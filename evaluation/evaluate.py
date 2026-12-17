"""Evaluate AdhikaarAI cross-lingual retrieval and authority routing across 50 stratified queries."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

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


def _compute_group_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    r1 = sum(1 for r in rows if r["rank"] == 1)
    r3 = sum(1 for r in rows if r["rank"] <= 3)
    r5 = sum(1 for r in rows if r["rank"] <= 5)
    mrr = sum(1.0 / r["rank"] for r in rows) / n
    auth = sum(1 for r in rows if r["auth_hit"])
    lats = [r["latency_ms"] for r in rows]
    sorted_lats = sorted(lats)
    return {
        "n": n,
        "r1_hits": r1,
        "r3_hits": r3,
        "r5_hits": r5,
        "recall_at_1": r1 / n,
        "recall_at_3": r3 / n,
        "recall_at_5": r5 / n,
        "mrr": mrr,
        "auth_hits": auth,
        "authority_accuracy": auth / n,
        "mean_latency_ms": statistics.mean(lats),
        "median_latency_ms": statistics.median(lats),
        "p95_latency_ms": sorted_lats[min(n - 1, int(0.95 * n))],
    }


def run_evaluation() -> Dict[str, float]:
    """Run all 50 stratified cross-lingual evaluation queries and write evaluation/results.md."""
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
    rows: List[Dict[str, Any]] = []

    for item in queries:
        t0 = time.perf_counter()
        q_vec = embedder.embed(item["query"], is_query=True, normalize=True)
        scores = np.einsum("ij,j->i", embeddings, q_vec)
        ranked_idx = np.argsort(-scores)
        anchor_scores = np.einsum("ij,j->i", anchors, q_vec)
        predicted_authority = anchor_names[int(np.argmax(anchor_scores))]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        ranked_ids = [record_ids[int(i)] for i in ranked_idx]
        expected_id = item["expected_id"]
        rank = ranked_ids.index(expected_id) + 1
        top1_rec = records[int(ranked_idx[0])]

        rows.append(
            {
                "id": item["id"],
                "tier": item.get("tier", "Standard"),
                "language": item["language"],
                "expected_id": expected_id,
                "top1_id": top1_rec["id"],
                "rank": rank,
                "top1_score": float(scores[ranked_idx[0]]),
                "expected_authority": item["expected_authority"],
                "predicted_authority": predicted_authority,
                "auth_hit": predicted_authority == item["expected_authority"],
                "latency_ms": elapsed_ms,
                "query": item["query"],
            }
        )

    overall = _compute_group_metrics(rows)
    tier_order: List[str] = []
    for r in rows:
        if r["tier"] not in tier_order:
            tier_order.append(r["tier"])

    statute_count = sum(1 for r in records if r.get("record_type") == "statutory_rule")
    case_count = len(records) - statute_count
    n = overall["n"]

    lines = [
        "# AdhikaarAI Cross-Lingual Evaluation Results",
        "",
        "- **Model**: `param2-embedding` (`BHARATGEN_API_URL`, `is_query=True` for queries, `is_query=False` for index & anchors)",
        f"- **Corpus Size**: {len(records)} records ({statute_count} statutory rules + {case_count} Indian court cases)",
        f"- **Test Queries**: {n} stratified cross-lingual queries across 11 Indian languages + Hinglish + English (Standard, Noisy/Colloquial, and Held-Out Court Precedents)",
        "",
        f"## Overall Summary Metrics ({n} Queries)",
        "",
        "| Metric | Score |",
        "| :--- | :--- |",
        f"| **Recall@1** | **{overall['recall_at_1']:.1%}** ({overall['r1_hits']}/{n}) |",
        f"| **Recall@3** | **{overall['recall_at_3']:.1%}** ({overall['r3_hits']}/{n}) |",
        f"| **Recall@5** | **{overall['recall_at_5']:.1%}** ({overall['r5_hits']}/{n}) |",
        f"| **MRR (Mean Reciprocal Rank)** | **{overall['mrr']:.4f}** |",
        f"| **Authority Routing Accuracy** | **{overall['authority_accuracy']:.1%}** ({overall['auth_hits']}/{n}) |",
        f"| **Mean Query Latency** | **{overall['mean_latency_ms']:.1f} ms** |",
        f"| **Median (p50) Latency** | **{overall['median_latency_ms']:.1f} ms** |",
        f"| **p95 Latency** | **{overall['p95_latency_ms']:.1f} ms** |",
        "",
        "## Tier-by-Tier Breakdown",
        "",
        "| Tier | Queries | Recall@1 | Recall@3 | Recall@5 | MRR | Authority Acc | Mean Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for tier in tier_order:
        t_rows = [r for r in rows if r["tier"] == tier]
        tm = _compute_group_metrics(t_rows)
        tn = tm["n"]
        lines.append(
            f"| {tier} | {tn} | {tm['recall_at_1']:.1%} ({tm['r1_hits']}/{tn}) | "
            f"{tm['recall_at_3']:.1%} ({tm['r3_hits']}/{tn}) | "
            f"{tm['recall_at_5']:.1%} ({tm['r5_hits']}/{tn}) | "
            f"{tm['mrr']:.4f} | {tm['authority_accuracy']:.1%} ({tm['auth_hits']}/{tn}) | "
            f"{tm['mean_latency_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Query Breakdown",
            "",
            "| ID | Tier | Language | Expected ID | Top-1 ID | Rank | Sim Score | Expected Authority | Routed Authority | Latency (ms) |",
            "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |",
        ]
    )
    for r in rows:
        rank_badge = (
            f"✅ {r['rank']}"
            if r["rank"] == 1
            else (f"🟡 {r['rank']}" if r["rank"] <= 5 else f"❌ {r['rank']}")
        )
        auth_badge = "✅" if r["auth_hit"] else "❌"
        lines.append(
            f"| {r['id']} | {r['tier']} | {r['language']} | `{r['expected_id']}` | `{r['top1_id']}` | "
            f"{rank_badge} | {r['top1_score']:.3f} | {r['expected_authority']} | "
            f"{auth_badge} {r['predicted_authority']} | {r['latency_ms']:.1f} |"
        )

    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[evaluate] Overall ({n}Q): Recall@1={overall['recall_at_1']:.1%} | "
        f"Recall@3={overall['recall_at_3']:.1%} | Recall@5={overall['recall_at_5']:.1%} | "
        f"MRR={overall['mrr']:.4f} | AuthorityAcc={overall['authority_accuracy']:.1%} | "
        f"MeanLatency={overall['mean_latency_ms']:.1f}ms"
    )
    print(f"[evaluate] Wrote report to {RESULTS_PATH}")
    return {
        "recall_at_1": overall["recall_at_1"],
        "recall_at_3": overall["recall_at_3"],
        "recall_at_5": overall["recall_at_5"],
        "mrr": overall["mrr"],
        "authority_accuracy": overall["authority_accuracy"],
        "mean_latency_ms": overall["mean_latency_ms"],
    }


if __name__ == "__main__":
    run_evaluation()
