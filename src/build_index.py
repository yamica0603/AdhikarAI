"""Build normalized Param 2 Embedding indices for records and authority anchors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.embedder import Param2Embedder, l2_normalize

DATA_DIR = Path(__file__).resolve().parent / "data"
RECORDS_PATH = DATA_DIR / "records.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
ANCHORS_PATH = DATA_DIR / "anchors.npy"
ANCHORS_META_PATH = DATA_DIR / "anchors_meta.json"

AUTHORITY_ANCHORS: List[Dict[str, Any]] = [
    {
        "name": "Consumer Court",
        "forum": "Consumer Commission (DCDRC / NCDRC) & National Consumer Helpline 1915",
        "portal": "https://consumerhelpline.gov.in",
        "description": (
            "Consumer Court, District Consumer Disputes Redressal Commission (DCDRC), "
            "Consumer Protection Act 2019, defective goods, faulty mobile phone or appliance, "
            "deficient service, e-commerce order refund refusal, warranty denial, hidden bank "
            "or airline flight cancellation refund, DGCA compensation, insurance claim rejection, "
            "TRAI telecom spam or broadband refund, hospital overbilling, coaching fee refund, "
            "electricity bill dispute, MRP overcharging, and failed UPI or ATM reversal."
        ),
        "key_rights": [
            "You have the right to a full refund, replacement, or repair if a product is defective or a service is cancelled/poor.",
            "Companies cannot refuse refunds using hidden 'no return' clauses for faulty goods or cancelled services.",
            "You can file a complaint online from home via the National Consumer Helpline (1915) without hiring a lawyer.",
            "You can claim compensation for mental harassment and extra expenses caused by unfair trade practices.",
        ],
    },
    {
        "name": "RERA Housing",
        "forum": "State RERA Authority & Real Estate Appellate Tribunal (REAT)",
        "portal": "https://rera.mohua.gov.in/",
        "description": (
            "RERA Housing, Real Estate Regulation and Development Act 2016, builder delay in "
            "flat or apartment possession, homebuyer refund with interest, monthly delay "
            "compensation, structural defects or seepage within 5 years of possession, "
            "10 percent advance booking cap before registered Agreement for Sale, hidden carpet "
            "area reduction, occupancy certificate, parking rights, builder fund diversion, "
            "and landlord illegally withholding tenant rent security deposit."
        ),
        "key_rights": [
            "You have the right to get possession of your flat on the exact date promised in your builder-buyer agreement.",
            "If the builder delays handover, you can either withdraw and get a 100% refund with interest or claim monthly interest for every month of delay.",
            "Builders cannot charge for 'super built-up area'—you only pay for actual RERA carpet area.",
            "Any structural defect within 5 years of possession must be repaired by the builder free of cost within 30 days.",
        ],
    },
    {
        "name": "Cyber Crime",
        "forum": "National Cyber Crime Reporting Portal & Helpline 1930",
        "portal": "https://cybercrime.gov.in",
        "description": (
            "Cyber Crime, Information Technology Act 2000 Sections 66C 66D 66E 67, online fraud, "
            "UPI phishing scam, OTP or KYC scam, digital arrest scam, fake loan or investment app, "
            "identity theft, email or social media account hacking, morphed photos, sextortion, "
            "non-consensual intimate image sharing, cyberstalking, and personal data breach."
        ),
        "key_rights": [
            "You have zero liability for unauthorized UPI/bank fraud if you report it immediately (within 3 working days to your bank and 1930).",
            "Dial 1930 immediately to freeze the fraudster's bank account before the stolen money is withdrawn.",
            "Sharing personal photos, blackmail, or online impersonation is a punishable crime—you can file an anonymous complaint online.",
            "Banks must reverse failed UPI/ATM debits automatically within T+1 to T+5 days or pay ₹100/day penalty.",
        ],
    },
    {
        "name": "Labor & Employment",
        "forum": "Labour Commissioner / Industrial Tribunal / ICC (POSH)",
        "portal": "https://labour.gov.in",
        "description": (
            "Labor and Employment, unpaid salary or withheld full and final settlement, illegal "
            "wage deductions, Payment of Wages Act, Code on Wages, gratuity denied after 5 years "
            "of continuous service, arbitrary termination or retrenchment without notice pay under "
            "Industrial Disputes Act, provident fund EPFO dispute, and workplace sexual harassment "
            "complaint under POSH Act."
        ),
        "key_rights": [
            "Your employer cannot withhold your earned salary or full-and-final settlement arbitrarily.",
            "After 1 year of continuous service, you cannot be terminated without prior written notice (or notice pay).",
            "Employers must deposit your PF (EPF) and ESI deductions—withholding PF after deducting it from salary is an offense.",
            "You have the right to a safe, harassment-free workplace (POSH Act) and 26 weeks of paid maternity leave (for eligible women employees).",
        ],
    },
    {
        "name": "RTI & Civic",
        "forum": "Public Information Officer (PIO) / CIC-SIC / CPGRAMS",
        "portal": "https://rti.gov.in",
        "description": (
            "RTI and Civic, Right to Information Act 2005, seeking government records or work "
            "status from Public Information Officer within 30 days or 48 hours for life and liberty, "
            "first appeal and second appeal to Information Commission, Rs 250 per day penalty on PIO, "
            "delayed ration card, pension, birth certificate, municipal water or road grievance on "
            "CPGRAMS, and DigiLocker traffic challan disputes."
        ),
        "key_rights": [
            "Any Indian citizen can demand official government records, file status, or fund usage details for just ₹10 (free for BPL cardholders).",
            "The government office must reply within 30 days (or 48 hours if it involves life or liberty).",
            "You do not need to give any reason for asking for information under the RTI Act.",
            "If you get no reply or a false reply, you can file a First Appeal and penalize the officer up to ₹25,000.",
        ],
    },
]


def format_record_for_embedding(record: Dict[str, str]) -> str:
    """Format a legal record as passage text for document embedding."""
    title = record.get("title", "").strip()
    statute_ref = record.get("statute_ref", "").strip()
    text = record.get("text", "").strip()
    return f"{title}\n{statute_ref}\n{text}".strip()


def build_index(batch_size: int = 25) -> None:
    """Embed records and authority anchors using Param 2 Embedding (`is_query=False`)."""
    if not RECORDS_PATH.exists():
        raise FileNotFoundError(
            f"{RECORDS_PATH} not found. Run `python -m src.prepare_data` first."
        )

    with open(RECORDS_PATH, "r", encoding="utf-8") as f:
        records: List[Dict[str, str]] = json.load(f)

    embedder = Param2Embedder()

    print(f"[build_index] Embedding {len(records)} legal records (is_query=False)...")
    record_texts = [format_record_for_embedding(rec) for rec in records]
    record_embeddings = embedder.embed(
        record_texts, is_query=False, batch_size=batch_size, normalize=True
    )
    record_embeddings = l2_normalize(record_embeddings)

    print(f"[build_index] Embedding {len(AUTHORITY_ANCHORS)} authority anchors (is_query=False)...")
    anchor_texts = [
        f"{anchor['name']} — {anchor['forum']}\n{anchor['description']}"
        for anchor in AUTHORITY_ANCHORS
    ]
    anchor_embeddings = embedder.embed(
        anchor_texts, is_query=False, batch_size=len(anchor_texts), normalize=True
    )
    anchor_embeddings = l2_normalize(anchor_embeddings)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, record_embeddings.astype(np.float32))
    np.save(ANCHORS_PATH, anchor_embeddings.astype(np.float32))

    clean_meta = [
        {
            "name": a["name"],
            "forum": a["forum"],
            "portal": a["portal"],
            "description": a["description"],
            "key_rights": a["key_rights"],
        }
        for a in AUTHORITY_ANCHORS
    ]
    with open(ANCHORS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(clean_meta, f, ensure_ascii=False, indent=2)

    print(
        f"[build_index] Saved {EMBEDDINGS_PATH} shape={record_embeddings.shape} "
        f"and {ANCHORS_PATH} shape={anchor_embeddings.shape}"
    )


if __name__ == "__main__":
    build_index()
