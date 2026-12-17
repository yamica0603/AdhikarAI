# AdhikaarAI Cross-Lingual Evaluation Results

- **Model**: `param2-embedding` (`BHARATGEN_API_URL`, `is_query=True` for queries, `is_query=False` for index & anchors)
- **Corpus Size**: 450 records (150 statutory rules + 300 Indian court cases)
- **Test Queries**: 50 stratified cross-lingual queries across 11 Indian languages + Hinglish + English (Standard, Noisy/Colloquial, and Held-Out Court Precedents)

## Overall Summary Metrics (50 Queries)

| Metric | Score |
| :--- | :--- |
| **Recall@1** | **92.0%** (46/50) |
| **Recall@3** | **100.0%** (50/50) |
| **Recall@5** | **100.0%** (50/50) |
| **MRR (Mean Reciprocal Rank)** | **0.9533** |
| **Authority Routing Accuracy** | **78.0%** (39/50) |
| **Mean Query Latency** | **1307.4 ms** |
| **Median (p50) Latency** | **1244.5 ms** |
| **p95 Latency** | **1932.8 ms** |

## Tier-by-Tier Breakdown

| Tier | Queries | Recall@1 | Recall@3 | Recall@5 | MRR | Authority Acc | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Tier 1: Standard | 20 | 100.0% (20/20) | 100.0% (20/20) | 100.0% (20/20) | 1.0000 | 80.0% (16/20) | 1221.8 |
| Tier 2: Noisy/Colloquial | 15 | 86.7% (13/15) | 100.0% (15/15) | 100.0% (15/15) | 0.9222 | 80.0% (12/15) | 1292.5 |
| Tier 3: Court Precedents | 15 | 86.7% (13/15) | 100.0% (15/15) | 100.0% (15/15) | 0.9222 | 73.3% (11/15) | 1436.3 |

## Per-Query Breakdown

| ID | Tier | Language | Expected ID | Top-1 ID | Rank | Sim Score | Expected Authority | Routed Authority | Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| q01 | Tier 1: Standard | Hindi | `hf_statute_031` | `hf_statute_031` | ✅ 1 | 0.873 | RERA Housing | ✅ RERA Housing | 1829.2 |
| q02 | Tier 1: Standard | Tamil | `hf_statute_003` | `hf_statute_003` | ✅ 1 | 0.858 | Consumer Court | ✅ Consumer Court | 1626.1 |
| q03 | Tier 1: Standard | Marathi | `hf_statute_071` | `hf_statute_071` | ✅ 1 | 0.888 | Cyber Crime | ✅ Cyber Crime | 1423.6 |
| q04 | Tier 1: Standard | Bengali | `hf_statute_122` | `hf_statute_122` | ✅ 1 | 0.836 | RTI & Civic | ✅ RTI & Civic | 889.4 |
| q05 | Tier 1: Standard | Hinglish | `hf_statute_092` | `hf_statute_092` | ✅ 1 | 0.891 | Labor & Employment | ✅ Labor & Employment | 892.2 |
| q06 | Tier 1: Standard | English | `hf_statute_050` | `hf_statute_050` | ✅ 1 | 0.746 | RERA Housing | ✅ RERA Housing | 910.7 |
| q07 | Tier 1: Standard | Hindi | `hf_statute_004` | `hf_statute_004` | ✅ 1 | 0.835 | Consumer Court | ❌ RERA Housing | 1046.6 |
| q08 | Tier 1: Standard | Telugu | `hf_statute_091` | `hf_statute_091` | ✅ 1 | 0.841 | Labor & Employment | ✅ Labor & Employment | 1892.5 |
| q09 | Tier 1: Standard | Gujarati | `hf_statute_063` | `hf_statute_063` | ✅ 1 | 0.865 | Cyber Crime | ✅ Cyber Crime | 1213.9 |
| q10 | Tier 1: Standard | Hindi | `hf_statute_138` | `hf_statute_138` | ✅ 1 | 0.903 | RTI & Civic | ✅ RTI & Civic | 1242.0 |
| q11 | Tier 1: Standard | Kannada | `hf_statute_051` | `hf_statute_051` | ✅ 1 | 0.817 | RERA Housing | ✅ RERA Housing | 1261.7 |
| q12 | Tier 1: Standard | Malayalam | `hf_statute_108` | `hf_statute_108` | ✅ 1 | 0.810 | Labor & Employment | ✅ Labor & Employment | 1184.1 |
| q13 | Tier 1: Standard | Punjabi | `hf_statute_128` | `hf_statute_128` | ✅ 1 | 0.813 | RTI & Civic | ✅ RTI & Civic | 1160.1 |
| q14 | Tier 1: Standard | Hinglish | `hf_statute_088` | `hf_statute_088` | ✅ 1 | 0.912 | Cyber Crime | ✅ Cyber Crime | 808.3 |
| q15 | Tier 1: Standard | English | `hf_statute_079` | `hf_statute_079` | ✅ 1 | 0.936 | Cyber Crime | ✅ Cyber Crime | 1419.2 |
| q16 | Tier 1: Standard | Marathi | `hf_statute_125` | `hf_statute_125` | ✅ 1 | 0.930 | RTI & Civic | ✅ RTI & Civic | 821.6 |
| q17 | Tier 1: Standard | Bengali | `hf_statute_053` | `hf_statute_053` | ✅ 1 | 0.831 | RERA Housing | ✅ RERA Housing | 1545.2 |
| q18 | Tier 1: Standard | Tamil | `hf_statute_095` | `hf_statute_095` | ✅ 1 | 0.873 | Labor & Employment | ❌ Cyber Crime | 1525.2 |
| q19 | Tier 1: Standard | Hindi | `hf_statute_007` | `hf_statute_007` | ✅ 1 | 0.752 | Consumer Court | ❌ RERA Housing | 921.6 |
| q20 | Tier 1: Standard | English | `hf_statute_024` | `hf_statute_024` | ✅ 1 | 0.921 | Consumer Court | ❌ Labor & Employment | 823.7 |
| q21 | Tier 2: Noisy/Colloquial | English | `hf_statute_112` | `hf_statute_112` | ✅ 1 | 0.869 | Labor & Employment | ✅ Labor & Employment | 918.4 |
| q22 | Tier 2: Noisy/Colloquial | Hinglish | `hf_statute_003` | `hf_statute_003` | ✅ 1 | 0.638 | Consumer Court | ✅ Consumer Court | 1560.5 |
| q23 | Tier 2: Noisy/Colloquial | Hindi | `hf_statute_061` | `hf_statute_075` | 🟡 3 | 0.735 | Cyber Crime | ✅ Cyber Crime | 1736.3 |
| q24 | Tier 2: Noisy/Colloquial | Marathi | `hf_statute_019` | `hf_statute_019` | ✅ 1 | 0.761 | Consumer Court | ❌ Cyber Crime | 1623.0 |
| q25 | Tier 2: Noisy/Colloquial | Tamil | `hf_statute_032` | `hf_statute_031` | 🟡 2 | 0.782 | RERA Housing | ✅ RERA Housing | 1223.5 |
| q26 | Tier 2: Noisy/Colloquial | Bengali | `hf_statute_121` | `hf_statute_121` | ✅ 1 | 0.826 | RTI & Civic | ✅ RTI & Civic | 1338.7 |
| q27 | Tier 2: Noisy/Colloquial | Telugu | `hf_statute_113` | `hf_statute_113` | ✅ 1 | 0.783 | Labor & Employment | ✅ Labor & Employment | 1246.9 |
| q28 | Tier 2: Noisy/Colloquial | Gujarati | `hf_statute_059` | `hf_statute_059` | ✅ 1 | 0.744 | RERA Housing | ✅ RERA Housing | 895.6 |
| q29 | Tier 2: Noisy/Colloquial | Hinglish | `hf_statute_087` | `hf_statute_087` | ✅ 1 | 0.806 | Cyber Crime | ✅ Cyber Crime | 859.6 |
| q30 | Tier 2: Noisy/Colloquial | English | `hf_statute_093` | `hf_statute_093` | ✅ 1 | 0.842 | Labor & Employment | ✅ Labor & Employment | 1809.8 |
| q31 | Tier 2: Noisy/Colloquial | Hindi | `hf_statute_006` | `hf_statute_006` | ✅ 1 | 0.827 | Consumer Court | ❌ Labor & Employment | 782.2 |
| q32 | Tier 2: Noisy/Colloquial | Marathi | `hf_statute_129` | `hf_statute_129` | ✅ 1 | 0.812 | RTI & Civic | ✅ RTI & Civic | 1485.8 |
| q33 | Tier 2: Noisy/Colloquial | Hinglish | `hf_statute_088` | `hf_statute_088` | ✅ 1 | 0.875 | Cyber Crime | ✅ Cyber Crime | 1350.4 |
| q34 | Tier 2: Noisy/Colloquial | English | `hf_statute_018` | `hf_statute_018` | ✅ 1 | 0.879 | Consumer Court | ❌ Labor & Employment | 1093.8 |
| q35 | Tier 2: Noisy/Colloquial | Hindi | `hf_statute_050` | `hf_statute_050` | ✅ 1 | 0.749 | RERA Housing | ✅ RERA Housing | 1463.3 |
| q36 | Tier 3: Court Precedents | English | `case_0001` | `case_0001` | ✅ 1 | 0.775 | RTI & Civic | ❌ RERA Housing | 903.2 |
| q37 | Tier 3: Court Precedents | Hindi | `case_0004` | `hf_statute_141` | 🟡 2 | 0.607 | RTI & Civic | ✅ RTI & Civic | 1391.1 |
| q38 | Tier 3: Court Precedents | English | `case_0017` | `case_0017` | ✅ 1 | 0.772 | Consumer Court | ❌ Labor & Employment | 1168.4 |
| q39 | Tier 3: Court Precedents | Hinglish | `case_0026` | `case_0026` | ✅ 1 | 0.772 | RERA Housing | ✅ RERA Housing | 1718.6 |
| q40 | Tier 3: Court Precedents | Punjabi | `case_0041` | `case_0041` | ✅ 1 | 0.759 | Labor & Employment | ✅ Labor & Employment | 1163.2 |
| q41 | Tier 3: Court Precedents | Marathi | `case_0051` | `case_0051` | ✅ 1 | 0.704 | RERA Housing | ✅ RERA Housing | 1191.9 |
| q42 | Tier 3: Court Precedents | Tamil | `case_0075` | `case_0075` | ✅ 1 | 0.729 | Labor & Employment | ✅ Labor & Employment | 1279.6 |
| q43 | Tier 3: Court Precedents | Hindi | `case_0107` | `case_0107` | ✅ 1 | 0.731 | RERA Housing | ✅ RERA Housing | 1932.8 |
| q44 | Tier 3: Court Precedents | Hindi | `case_0119` | `case_0119` | ✅ 1 | 0.711 | RTI & Civic | ❌ Labor & Employment | 1204.0 |
| q45 | Tier 3: Court Precedents | Bengali | `case_0131` | `case_0131` | ✅ 1 | 0.731 | RERA Housing | ✅ RERA Housing | 1112.6 |
| q46 | Tier 3: Court Precedents | English | `case_0179` | `case_0179` | ✅ 1 | 0.693 | Labor & Employment | ✅ Labor & Employment | 2127.5 |
| q47 | Tier 3: Court Precedents | Gujarati | `case_0185` | `case_0077` | 🟡 3 | 0.672 | RERA Housing | ✅ RERA Housing | 1607.0 |
| q48 | Tier 3: Court Precedents | Hindi | `case_0215` | `case_0215` | ✅ 1 | 0.684 | Consumer Court | ❌ RERA Housing | 1033.9 |
| q49 | Tier 3: Court Precedents | Marathi | `case_0245` | `case_0245` | ✅ 1 | 0.714 | RERA Housing | ✅ RERA Housing | 2074.6 |
| q50 | Tier 3: Court Precedents | Tamil | `case_0263` | `case_0263` | ✅ 1 | 0.764 | Labor & Employment | ✅ Labor & Employment | 1637.0 |
