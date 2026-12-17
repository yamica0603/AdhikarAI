# AdhikaarAI Cross-Lingual Evaluation Results

- **Model**: `param2-embedding` (`BHARATGEN_API_URL`, `is_query=True` for queries, `is_query=False` for index & anchors)
- **Corpus Size**: 450 records (150 statutory rules + 300 Indian court cases)
- **Test Queries**: 20 cross-lingual queries across Hindi, Tamil, Marathi, Bengali, Telugu, Gujarati, Kannada, Malayalam, Punjabi, Hinglish, and English

## Summary Metrics

| Metric | Score |
| :--- | :--- |
| **Recall@1** | **100.0%** (20/20) |
| **Recall@3** | **100.0%** (20/20) |
| **MRR (Mean Reciprocal Rank)** | **1.0000** |
| **Authority Routing Accuracy** | **80.0%** (16/20) |
| **Mean Query Latency** | **2286.8 ms** |
| **Median (p50) Latency** | **1955.1 ms** |
| **p95 Latency** | **4427.0 ms** |

## Per-Query Breakdown

| ID | Language | Expected ID | Top-1 ID | Rank | Sim Score | Expected Authority | Routed Authority | Latency (ms) |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| q01 | Hindi | `hf_statute_031` | `hf_statute_031` | ✅ 1 | 0.873 | RERA Housing | ✅ RERA Housing | 2600.9 |
| q02 | Tamil | `hf_statute_003` | `hf_statute_003` | ✅ 1 | 0.858 | Consumer Court | ✅ Consumer Court | 1575.6 |
| q03 | Marathi | `hf_statute_071` | `hf_statute_071` | ✅ 1 | 0.888 | Cyber Crime | ✅ Cyber Crime | 1699.6 |
| q04 | Bengali | `hf_statute_122` | `hf_statute_122` | ✅ 1 | 0.836 | RTI & Civic | ✅ RTI & Civic | 2049.2 |
| q05 | Hinglish | `hf_statute_092` | `hf_statute_092` | ✅ 1 | 0.891 | Labor & Employment | ✅ Labor & Employment | 4301.0 |
| q06 | English | `hf_statute_050` | `hf_statute_050` | ✅ 1 | 0.746 | RERA Housing | ✅ RERA Housing | 1841.2 |
| q07 | Hindi | `hf_statute_004` | `hf_statute_004` | ✅ 1 | 0.835 | Consumer Court | ❌ RERA Housing | 3483.7 |
| q08 | Telugu | `hf_statute_091` | `hf_statute_091` | ✅ 1 | 0.841 | Labor & Employment | ✅ Labor & Employment | 1739.3 |
| q09 | Gujarati | `hf_statute_063` | `hf_statute_063` | ✅ 1 | 0.865 | Cyber Crime | ✅ Cyber Crime | 1949.0 |
| q10 | Hindi | `hf_statute_138` | `hf_statute_138` | ✅ 1 | 0.903 | RTI & Civic | ✅ RTI & Civic | 2223.7 |
| q11 | Kannada | `hf_statute_051` | `hf_statute_051` | ✅ 1 | 0.817 | RERA Housing | ✅ RERA Housing | 4427.0 |
| q12 | Malayalam | `hf_statute_108` | `hf_statute_108` | ✅ 1 | 0.810 | Labor & Employment | ✅ Labor & Employment | 1961.3 |
| q13 | Punjabi | `hf_statute_128` | `hf_statute_128` | ✅ 1 | 0.813 | RTI & Civic | ✅ RTI & Civic | 1725.8 |
| q14 | Hinglish | `hf_statute_088` | `hf_statute_088` | ✅ 1 | 0.912 | Cyber Crime | ✅ Cyber Crime | 3024.4 |
| q15 | English | `hf_statute_079` | `hf_statute_079` | ✅ 1 | 0.936 | Cyber Crime | ✅ Cyber Crime | 1691.4 |
| q16 | Marathi | `hf_statute_125` | `hf_statute_125` | ✅ 1 | 0.930 | RTI & Civic | ✅ RTI & Civic | 2091.1 |
| q17 | Bengali | `hf_statute_053` | `hf_statute_053` | ✅ 1 | 0.831 | RERA Housing | ✅ RERA Housing | 1889.4 |
| q18 | Tamil | `hf_statute_095` | `hf_statute_095` | ✅ 1 | 0.873 | Labor & Employment | ❌ Cyber Crime | 1654.1 |
| q19 | Hindi | `hf_statute_007` | `hf_statute_007` | ✅ 1 | 0.752 | Consumer Court | ❌ RERA Housing | 1308.1 |
| q20 | English | `hf_statute_024` | `hf_statute_024` | ✅ 1 | 0.921 | Consumer Court | ❌ Labor & Employment | 2500.1 |
