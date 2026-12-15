# Domain-Routed Enterprise RAG

Local, zero-API-key **Domain-Routed Retrieval-Augmented Generation (RAG)** system built with ChromaDB, Ollama, Cross-Encoder reranking, and DeepEval 5-metric evaluation across enterprise domains (`covidqa`, `finqa`, `techqa`).

## Domain Evaluations

### 1. Healthcare / Biomedical (`covidqa`)
Full report: [`evaluation/covidqa_final/README.md`](evaluation/covidqa_final/README.md)

Unseen, zero-leakage evaluation on **15 stratified test rows** (`data/subsets/covidqa_test.csv`, `seed=99`, 0 overlap with `train`):

| Component | Baseline | Final Tuned Config |
|---|---|---|
| **Chunking** | Word/space split (`600 / 120`) | **Sentence-boundary split** (`600 / 120`, `exp_nomic_sent_600_120`) |
| **Embeddings** | `nomic-embed-text` (Ollama) | `nomic-embed-text` (Ollama) |
| **Domain Routing** | None (all domains mixed) | **`where={"source": "covidqa"}`** |
| **Reranker** | `ms-marco-MiniLM-L-6-v2` (`fetch_k=5`) | `ms-marco-MiniLM-L-6-v2` (**`fetch_k=15 -> top_k=5`**) |
| **Generator** | `qwen2.5:7b` | **`gemma3:12b`** (`temperature=0`, `num_ctx=8192`) + `qwen2.5:3b` 1-retry loop |
| **Judge** | `qwen2.5:7b` (`temperature=0`) | **`qwen2.5:14b`** (`temperature=0`, `num_ctx=4096`, `include_reason=True`) |

#### Results (`n = 15` unseen test rows)

| Metric | Baseline (`7B` judge) | Final (`14B` judge) | Pass Rate (`>=0.7`) | Audited Ground Truth |
|---|---:|---:|---:|---|
| **Contextual Recall** | `0.6667` | **`0.8400`** (**+0.1733**) | **80.0%** (`12/15`) | **`0.9000`** on the `14` answerable rows |
| **Contextual Precision** | `0.5689` | **`0.6870`** (**+0.1181**) | **60.0%** (`9/15`) | **`0.7361`** on the `14` answerable rows |
| **Faithfulness** | `0.6556` | **`0.7900`** (**+0.1344**) | **73.3%** (`11/15`) | **0 hallucinations** across all 15 rows |
| **Correctness (`GEval`)** | `0.7533` | `0.5200` | `33.3%` (`5/15`) | **11-12 / 15 (`~73-80%`)** factually accurate |
| **Completeness (`GEval`)** | `0.6400` | `0.5667` | `40.0%` (`6/15`) | **`0.6667`** all 15 / **`0.7692`** on `13` valid rows |

Key failure-audit findings (see [`evaluation/covidqa_final/README.md`](evaluation/covidqa_final/README.md) for per-ID details):
- **Unanswerable dataset artifact (`id=1271`)**: source passage truncates mid-sentence, capping raw 15-row Recall/Precision averages (`0.9000` / `0.7361` on the 14 answerable rows).
- **Underspecified queries (`id=711`, `id=1428`)**: generic queries with no topic keywords across 100+ studies.
- **Cross-domain leakage fixed (`id=558`)**: `--source-filter covidqa` + sentence-boundary chunking + `fetch_k=15` improved Recall from `0.00` to `1.00`.
- **Judge calibration**: upgrading the judge from `qwen2.5:7b` to `qwen2.5:14b` eliminated false `0.00`s, with **0 actual hallucinations** verified in manual audit.

### 2. Financial (`finqa`)
In progress (`evaluation/finqa/` & table-aware chunking experiments).
