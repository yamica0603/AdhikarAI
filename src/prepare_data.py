"""Prepare the AdhikaarAI legal corpus in `src/data/records.json` 100% from Hugging Face.

Loads:
1. 150 Indian statutory & legal Q&A records from `viber1/indian-law-dataset`
   (with dynamic column inspection and fallback to `Exploration-Lab/IL-TUR`
   `statutes` / `opennyaiorg/InJudgements_dataset`), tagged to the 5 citizen
   redressal authorities via keyword mapping.
2. 300 Indian court judgments from `Exploration-Lab/IL-TUR` (`lsi` split),
   falling back to `opennyaiorg/InJudgements_dataset` streaming and the open
   `rishiai/indian-court-judgements-and-its-summaries` dataset.

Zero hand-written or synthetic records are included.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from datasets import load_dataset
from dotenv import load_dotenv

DATA_DIR = Path(__file__).resolve().parent / "data"
RECORDS_PATH = DATA_DIR / "records.json"
STATUTORY_TARGET = 150
COURT_CASE_TARGET = 300

AUTHORITY_PORTALS: Dict[str, str] = {
    "Consumer Court": "https://consumerhelpline.gov.in",
    "RERA Housing": "https://rera.mohua.gov.in/",
    "Cyber Crime": "https://cybercrime.gov.in",
    "Labor & Employment": "https://labour.gov.in",
    "RTI & Civic": "https://rti.gov.in",
}

AUTHORITY_FORUMS: Dict[str, str] = {
    "Consumer Court": "Consumer Commission (DCDRC / NCDRC) & National Consumer Helpline 1915",
    "RERA Housing": "State RERA Authority / Real Estate Appellate Tribunal (REAT)",
    "Cyber Crime": "National Cyber Crime Reporting Portal & Helpline 1930 (cybercrime.gov.in)",
    "Labor & Employment": "Labour Commissioner / Industrial Tribunal / ICC (POSH)",
    "RTI & Civic": "Public Information Officer (PIO) / CIC-SIC / CPGRAMS",
}

AUTHORITY_KEYWORDS: List[Tuple[str, str, Tuple[str, ...]]] = [
    (
        "Consumer Court",
        AUTHORITY_FORUMS["Consumer Court"],
        ("consumer", "defective", "refund", "insurance", "service deficiency", "goods", "warranty", "bank"),
    ),
    (
        "RERA Housing",
        AUTHORITY_FORUMS["RERA Housing"],
        ("rera", "flat", "apartment", "builder", "promoter", "allottee", "possession", "real estate", "housing"),
    ),
    (
        "Cyber Crime",
        AUTHORITY_FORUMS["Cyber Crime"],
        ("cyber", "online fraud", "phishing", "information technology act", "otp", "upi", "computer", "hack", "data"),
    ),
    (
        "Labor & Employment",
        AUTHORITY_FORUMS["Labor & Employment"],
        ("wages", "salary", "workman", "labour", "labor", "gratuity", "termination", "retrenchment", "employee", "provident"),
    ),
    (
        "RTI & Civic",
        AUTHORITY_FORUMS["RTI & Civic"],
        ("right to information", "rti", "public information officer", "municipal", "civic", "pension", "ration"),
    ),
]

NOISE_FILTER_RX = re.compile(
    r"\b(assessee|income-tax|income tax|itr|e-verification|vivad se vishwas|"
    r"section 234|section 139|form 15c|tds|taxpayer|assessment year|271db|"
    r"his majesty|clerk or servant|scheduled tribes|war or depredation|sikkim|"
    r"agricultural lands|thikka|homestead tenancy)\b",
    re.IGNORECASE,
)

STATUTORY_DOMAIN_PATTERNS: Dict[str, List[Tuple[str, int]]] = {
    "Consumer Court": [
        (r"\b(consumer protection act|consumer rights|consumer forum|consumer court)\b", 10),
        (r"\b(sale of goods|warranty|defective|breach of contract|section 420|cheating and dishonestly|indemnity clause)\b", 6),
        (r"\b(contract act|criminal breach of trust|section 405|fraud|compensation|remedy|buyer|seller|oral contracts|dispute resolution|insolvency)\b", 3),
    ],
    "RERA Housing": [
        (r"\b(real estate \(regulation and development\) act|rera|landlord|tenant|lease agreement|tenancy|sublet)\b", 10),
        (r"\b(house-trespass|house-breaking|criminal trespass|eviction|housing|article 300a|deprivation of property)\b", 6),
        (r"\b(power of attorney.*property|transfer of property|immovable property|property transactions|works contract|estate)\b", 3),
    ],
    "Cyber Crime": [
        (r"\b(it act 2000|information technology act|personal data protection|data localization|biometric)\b", 10),
        (r"\b(online blackmail\w*|online defamation|online harassment|cyber\w*|hacking|electronic communication|cryptocurrenc\w*)\b", 6),
        (r"\b(privacy|digital|social media|fake online|identity theft|unauthorized)\b", 3),
    ],
    "Labor & Employment": [
        (r"\b(employment contract|labour codes|non-compete|vishaka|sexual harassment|termination clause|354a|509|manual scavenging)\b", 9),
        (r"\b(forced labour|public employment|industrial and labor|trade unions|welfare of labour|maternity|gratuity|wages)\b", 6),
        (r"\b(employee|employer|article 16|article 23|article 24|article 41|article 42|article 43)\b", 3),
    ],
    "RTI & Civic": [
        (r"\b(right to information|rti act|public information|information commission)\b", 10),
        (r"\b(public interest litigation|pil|writ petition|natural justice|municipalities|panchayat\w*|article 21|article 32|fundamental rights)\b", 6),
        (r"\b(citizen\w*|pension|grievance|public authority|administrative law)\b", 3),
    ],
}


def clean_text(raw: str, max_chars: int = 1800) -> str:
    """Normalize whitespace and truncate cleanly at a word boundary."""
    text = re.sub(r"\s+", " ", str(raw or "")).strip()
    if len(text) <= max_chars:
        return text
    cutoff = text.rfind(" ", 0, max_chars)
    return text[: cutoff if cutoff > 200 else max_chars].rstrip() + "..."


def infer_authority(text: str) -> Tuple[str, str]:
    """Assign an informative domain category and forum tag using keyword matching."""
    lowered = text.lower()
    for category, forum, keywords in AUTHORITY_KEYWORDS:
        if any(kw in lowered for kw in keywords):
            return category, forum
    return "Constitutional & Court Precedent", "High Court / Supreme Court Precedent"


def _extract_qa_fields(row: Dict[str, object]) -> Tuple[str, str]:
    """Dynamically inspect dataset columns and extract (question/title, body)."""
    col_map = {k.lower(): k for k in row.keys()}
    q_key: Optional[str] = next(
        (col_map[c] for c in ("instruction", "question", "prompt", "title", "query") if c in col_map),
        None,
    )
    a_key: Optional[str] = next(
        (col_map[c] for c in ("response", "answer", "output", "completion", "text", "context") if c in col_map),
        None,
    )
    if q_key and a_key and q_key != a_key:
        return clean_text(str(row.get(q_key, "")), 220), clean_text(str(row.get(a_key, "")), 1600)
    raw_val = row.get(a_key or q_key or next(iter(row.keys())), "")
    if isinstance(raw_val, list):
        raw_val = " ".join(str(x) for x in raw_val)
    body = clean_text(str(raw_val), 1600)
    title = clean_text(body, 110)
    return title, body


def _score_statutory_category(title: str, body: str) -> Tuple[Optional[str], int]:
    """Score a statutory Q&A record against the 5 authority categories."""
    best_cat: Optional[str] = None
    best_score = 0
    for cat, weighted_pats in STATUTORY_DOMAIN_PATTERNS.items():
        score = (
            sum(w for pat, w in weighted_pats if re.search(pat, title, re.IGNORECASE)) * 2
            + sum(w for pat, w in weighted_pats if re.search(pat, body, re.IGNORECASE))
        )
        if score > best_score:
            best_cat = cat
            best_score = score
    return best_cat, best_score


def _extract_statute_ref(title: str, body: str) -> str:
    """Extract referenced Indian Act/Article/Section or default label."""
    m = re.search(
        r"(Article\s+\d+[A-Z]?|Section\s+\d+[A-Z]?|"
        r"Consumer Protection Act,?\s*\d{4}|Real Estate.*?Act,?\s*\d{4}|"
        r"IT Act,?\s*\d{4}|Information Technology Act,?\s*\d{4}|"
        r"Right to Information.*?Act,?\s*\d{4}|Indian Contract Act,?\s*\d{4}|"
        r"Sale of Goods Act,?\s*\d{4}|Indian Penal Code|Draft Labour Codes)",
        f"{title} {body}",
        re.IGNORECASE,
    )
    return m.group(1) if m else "Indian Statutory Law Q&A"


def _load_statutory_from_viber(limit: int) -> List[Dict[str, str]]:
    """Load and balance ~150 Indian statutory & legal Q&A records from viber1/indian-law-dataset."""
    ds = load_dataset("viber1/indian-law-dataset", split="train")
    per_bucket_target = limit // len(STATUTORY_DOMAIN_PATTERNS)

    seen_titles = set()
    candidates: List[Tuple[int, str, int, str, str]] = []
    fallback_pool: List[Tuple[int, str, str]] = []

    for idx, row in enumerate(ds):
        title, body = _extract_qa_fields(row)
        if len(title) < 18 or len(body) < 60:
            continue
        norm_title = title.lower()
        if norm_title in seen_titles:
            continue
        combined = f"{title} {body}"
        if NOISE_FILTER_RX.search(combined):
            continue
        if any(p in norm_title for p in ("in this context", "what happened to section", "refer to question")):
            continue
        seen_titles.add(norm_title)

        cat, score = _score_statutory_category(title, body)
        if cat and score >= 4:
            candidates.append((score, cat, idx, title, body))
        else:
            fallback_pool.append((idx, title, body))

    candidates.sort(key=lambda item: (-item[0], item[2]))
    buckets: Dict[str, List[Tuple[int, int, str, str]]] = {k: [] for k in STATUTORY_DOMAIN_PATTERNS}
    leftovers: List[Tuple[int, str, int, str, str]] = []

    for score, cat, idx, title, body in candidates:
        if len(buckets[cat]) < per_bucket_target:
            buckets[cat].append((score, idx, title, body))
        else:
            leftovers.append((score, cat, idx, title, body))

    selected: List[Tuple[str, int, str, str]] = []
    for cat, items in buckets.items():
        for _, idx, title, body in items:
            selected.append((cat, idx, title, body))

    # Top up to exact `limit` with highest-scoring remaining domain records if needed.
    for _, cat, idx, title, body in leftovers:
        if len(selected) >= limit:
            break
        selected.append((cat, idx, title, body))

    for idx, title, body in fallback_pool:
        if len(selected) >= limit:
            break
        cat, _ = infer_authority(f"{title} {body}")
        selected.append((cat, idx, title, body))

    records: List[Dict[str, str]] = []
    for pos, (cat, _, title, body) in enumerate(selected[:limit], start=1):
        forum = AUTHORITY_FORUMS.get(cat, "High Court / Supreme Court Precedent")
        rec: Dict[str, str] = {
            "id": f"hf_statute_{pos:03d}",
            "title": title,
            "category": cat,
            "forum": forum,
            "statute_ref": _extract_statute_ref(title, body),
            "source": "viber1/indian-law-dataset",
            "record_type": "statutory_rule",
            "text": clean_text(f"{title}\n{body}", max_chars=1700),
        }
        if cat in AUTHORITY_PORTALS:
            rec["portal"] = AUTHORITY_PORTALS[cat]
        records.append(rec)
    return records


def _load_statutory_from_iltur(limit: int) -> List[Dict[str, str]]:
    """Fallback statutory loader using Exploration-Lab/IL-TUR (lsi statutes split)."""
    ds = load_dataset("Exploration-Lab/IL-TUR", "lsi", split="statutes", streaming=True)
    records: List[Dict[str, str]] = []
    for row in ds:
        title, body = _extract_qa_fields(row)
        if len(body) < 40:
            continue
        cat, forum = infer_authority(f"{title} {body}")
        rec: Dict[str, str] = {
            "id": f"hf_statute_{len(records) + 1:03d}",
            "title": title,
            "category": cat,
            "forum": forum,
            "statute_ref": str(row.get("id", "IL-TUR Statute")),
            "source": "Exploration-Lab/IL-TUR (lsi/statutes)",
            "record_type": "statutory_rule",
            "text": body,
        }
        if cat in AUTHORITY_PORTALS:
            rec["portal"] = AUTHORITY_PORTALS[cat]
        records.append(rec)
        if len(records) >= limit:
            break
    return records


def load_statutory_records(limit: int = STATUTORY_TARGET) -> Tuple[List[Dict[str, str]], str]:
    """Load ~150 Indian statutory & legal Q&A records from Hugging Face."""
    loaders = [
        ("viber1/indian-law-dataset", _load_statutory_from_viber),
        ("Exploration-Lab/IL-TUR (lsi/statutes)", _load_statutory_from_iltur),
    ]
    errors: List[str] = []
    for name, loader in loaders:
        try:
            print(f"[prepare_data] Loading up to {limit} statutory Q&A records from {name}...")
            records = loader(limit)
            if records:
                print(f"[prepare_data] Loaded {len(records)} statutory records from {name}.")
                return records, name
            errors.append(f"{name}: returned 0 records")
        except Exception as exc:
            print(f"[prepare_data] {name} unavailable ({exc}); trying fallback...")
            errors.append(f"{name}: {exc}")
    raise RuntimeError("All statutory dataset loaders failed:\n" + "\n".join(errors))


def _format_court_record(
    idx: int,
    title: str,
    text: str,
    source: str,
    statute_ref: str,
) -> Dict[str, str]:
    category, forum = infer_authority(text)
    record: Dict[str, str] = {
        "id": f"case_{idx:04d}",
        "title": title,
        "category": category,
        "forum": forum,
        "statute_ref": statute_ref,
        "source": source,
        "record_type": "court_case",
        "text": text,
    }
    if category in AUTHORITY_PORTALS:
        record["portal"] = AUTHORITY_PORTALS[category]
    return record


def _load_from_iltur(limit: int) -> List[Dict[str, str]]:
    """Primary dataset: Exploration-Lab/IL-TUR (lsi split)."""
    ds = load_dataset("Exploration-Lab/IL-TUR", "lsi", split="train", streaming=True)
    records: List[Dict[str, str]] = []
    for row in ds:
        raw_text = row.get("text", "")
        joined = " ".join(str(s) for s in raw_text) if isinstance(raw_text, list) else str(raw_text)
        cleaned = clean_text(joined, max_chars=1600)
        if len(cleaned) < 80:
            continue
        case_id = str(row.get("id", len(records) + 1))
        labels = row.get("labels", [])
        statute_ref = (
            f"IL-TUR LSI Labels: {', '.join(map(str, labels[:4]))}"
            if labels
            else "IL-TUR Legal Statute Identification"
        )
        records.append(
            _format_court_record(
                idx=len(records) + 1,
                title=f"Indian Court Case #{case_id}",
                text=cleaned,
                source="Exploration-Lab/IL-TUR (lsi)",
                statute_ref=statute_ref,
            )
        )
        if len(records) >= limit:
            break
    return records


def _load_from_injudgements(limit: int) -> List[Dict[str, str]]:
    """Fallback dataset 1: opennyaiorg/InJudgements_dataset (streaming)."""
    ds = load_dataset("opennyaiorg/InJudgements_dataset", split="train", streaming=True)
    records: List[Dict[str, str]] = []
    for row in ds:
        raw_text = row.get("Text") or row.get("text") or row.get("judgment") or ""
        cleaned = clean_text(str(raw_text), max_chars=1600)
        if len(cleaned) < 80:
            continue
        case_title = str(
            row.get("Case_Title")
            or row.get("title")
            or f"InJudgements Case #{len(records) + 1}"
        )
        court = str(row.get("Court") or row.get("court") or "Indian Court Judgment")
        records.append(
            _format_court_record(
                idx=len(records) + 1,
                title=clean_text(case_title, max_chars=140),
                text=cleaned,
                source="opennyaiorg/InJudgements_dataset",
                statute_ref=court,
            )
        )
        if len(records) >= limit:
            break
    return records


def _load_from_open_indian_judgements(limit: int) -> List[Dict[str, str]]:
    """Fallback dataset 2 (ungated): rishiai/indian-court-judgements-and-its-summaries."""
    ds = load_dataset(
        "rishiai/indian-court-judgements-and-its-summaries",
        split="train",
        streaming=True,
    )
    records: List[Dict[str, str]] = []
    for row in ds:
        summary = clean_text(row.get("Summary", ""), max_chars=900)
        judgment = clean_text(row.get("Judgment", ""), max_chars=800)
        combined = f"{summary} | Excerpt: {judgment}" if summary else judgment
        combined = clean_text(combined, max_chars=1600)
        if len(combined) < 80:
            continue
        case_id = str(row.get("ID", len(records) + 1))
        first_line = clean_text(judgment, max_chars=110)
        records.append(
            _format_court_record(
                idx=len(records) + 1,
                title=f"Indian Judgment #{case_id}: {first_line}",
                text=combined,
                source="rishiai/indian-court-judgements-and-its-summaries",
                statute_ref="Indian Supreme Court / High Court Precedent",
            )
        )
        if len(records) >= limit:
            break
    return records


def load_court_records(limit: int = COURT_CASE_TARGET) -> Tuple[List[Dict[str, str]], str]:
    """Try Exploration-Lab/IL-TUR (lsi) first, then streaming fallbacks."""
    loaders = [
        ("Exploration-Lab/IL-TUR (lsi)", _load_from_iltur),
        ("opennyaiorg/InJudgements_dataset", _load_from_injudgements),
        (
            "rishiai/indian-court-judgements-and-its-summaries",
            _load_from_open_indian_judgements,
        ),
    ]
    errors: List[str] = []
    for name, loader in loaders:
        try:
            print(f"[prepare_data] Attempting to load {limit} records from {name}...")
            records = loader(limit)
            if len(records) >= limit:
                print(f"[prepare_data] Loaded {len(records)} records from {name}.")
                return records, name
            errors.append(f"{name}: only returned {len(records)} records")
        except Exception as exc:
            print(f"[prepare_data] {name} unavailable ({exc}); trying fallback...")
            errors.append(f"{name}: {exc}")
    raise RuntimeError("All dataset loaders failed:\n" + "\n".join(errors))


def build_records() -> List[Dict[str, str]]:
    """Build combined corpus 100% from Hugging Face datasets (~150 statutory Q&A + 300 court cases)."""
    load_dotenv(override=False)
    statutory_records, statutory_src = load_statutory_records(STATUTORY_TARGET)
    court_records, court_src = load_court_records(COURT_CASE_TARGET)
    combined = statutory_records + court_records

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(RECORDS_PATH, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    print(
        f"[prepare_data] Saved {len(combined)} records "
        f"({len(statutory_records)} statutory Q&A from {statutory_src} + "
        f"{len(court_records)} court cases from {court_src}) to {RECORDS_PATH}"
    )
    return combined


if __name__ == "__main__":
    build_records()
