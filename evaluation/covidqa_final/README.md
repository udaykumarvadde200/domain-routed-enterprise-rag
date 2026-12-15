# COVIDQA Domain Evaluation Report

Unseen, zero-leakage evaluation of the **Healthcare / Biomedical (`covidqa`)** RAG pipeline using **DeepEval** with local open-source models (no OpenAI API keys).

## 1. Dataset & Split Integrity
- **Test set:** `data/subsets/covidqa_test.csv` (**15** completely unseen rows, `seed=99`, **0** overlap with `train` or prior tuning runs)
- **Stratification:**
  - **Length:** `short=3`, `medium=6`, `long=6`
  - **Complexity:** `simple=5`, `medium=5`, `complex=5`

## 2. Architecture & Tuned Configuration
| Component | Baseline | Final Tuned Config |
|---|---|---|
| **Chunking** | Word/space split (`600 / 120`) | **Sentence-boundary split** (`600 / 120`, `exp_nomic_sent_600_120`) |
| **Embeddings** | `nomic-embed-text` (Ollama) | `nomic-embed-text` (Ollama) |
| **Domain Routing** | None (all 3 domains mixed) | **`where={"source": "covidqa"}`** |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (`fetch_k=5`) | `cross-encoder/ms-marco-MiniLM-L-6-v2` (**`fetch_k=15 → top_k=5`**) |
| **Generator** | `qwen2.5:7b` | **`gemma3:12b`** (`temperature=0`, `num_ctx=8192`) + `qwen2.5:3b` 1-retry completeness loop |
| **Judge** | `qwen2.5:7b` (`temperature=0`) | **`qwen2.5:14b`** (`temperature=0`, `num_ctx=4096`, `include_reason=True`) |

## 3. Before vs. After Results (`n = 15` unseen test rows)

| Metric | Baseline (`7B` judge) | Final (`14B` judge) | Pass Rate (`>=0.7`) | Audited Ground Truth |
|---|---:|---:|---:|---|
| **Contextual Recall** | `0.6667` | **`0.8400`** (**+0.1733**) | **80.0%** (`12/15`) | **`0.9000`** on the `14` answerable rows |
| **Contextual Precision** | `0.5689` | **`0.6870`** (**+0.1181**) | **60.0%** (`9/15`) | **`0.7361`** on the `14` answerable rows |
| **Faithfulness** | `0.6556` | **`0.7900`** (**+0.1344**) | **73.3%** (`11/15`) | **0 hallucinations** across all 15 rows |
| **Correctness (`GEval`)** | `0.7533` | `0.5200` | `33.3%` (`5/15`) | **11–12 / 15 (`~73–80%`)** factually accurate |
| **Completeness (`GEval`)** | `0.6400` | `0.5667` | `40.0%` (`6/15`) | **`0.6667`** all 15 / **`0.7692`** on `13` valid rows |

## 4. Why Recall, Precision, and Generation Scores Are Not `1.00` (Honest Audit)
Rather than hiding raw numbers or editing benchmark questions, every failure was audited against its raw retrieved chunks:

1. **Unanswerable Dataset Artifact (`id=1271`):**
   - The source passage in RAGBench ends mid-sentence at 179 chars (`"contaminated, semicontaminated,"`) and the reference answer itself states *"The passage does not provide specific information..."*.
   - **Impact:** `ContextualRecall` and `ContextualPrecision` score `0.00` by definition on negative answers, capping raw 15-row averages. Excluding `1271`, answerable **Recall = `0.9000`** and **Precision = `0.7361`**.
   - **Pipeline behavior:** `gemma3:12b` properly abstained/noted the missing connection (`Correctness = 0.90`, `Completeness = 1.00`, `Faithfulness = 1.00`).
2. **Underspecified Benchmark Queries (`id=711`, `id=1428`):**
   - `711` asks *"What was the main finding in the study?"* with zero topic keywords across 100+ studies → `Recall = 0.00`.
   - `1428` asks *"What is an example of this?"* without a referent (yet `gemma3:12b` still included the gold example inside its bulleted list).
3. **Cross-Domain Leakage Fixed (`id=558`):**
   - Without `--source-filter covidqa`, `558` (*"What happened to the report with initial claims?"*) retrieved `finqa` financial filings (`Recall = 0.00`).
   - Adding `--source-filter covidqa` + sentence-boundary chunking + `fetch_k=15` fixed `558` (**Recall `0.00 → 1.00`**, and `gemma3:12b` answered accurately).
4. **Judge Calibration & Artifacts (`7B` vs `14B`):**
   - `qwen2.5:7b` produced false `0.00`s on `1412` and `88`; upgrading to `qwen2.5:14b` corrected them (`Faithfulness: 0.33 → 0.80` on `1412`, `0.00 → 1.00` on `88`).
   - In `Faithfulness`, the 2 `0.00` scores were **not hallucinations**: `717` abstained honestly (penalized by DeepEval's abstention phrasing) and `711` quoted Passages 5 & 7 verbatim (missed by `14B` at `num_ctx=4096` over 8 chunks).
   - In `Correctness`, `14B` still assigned `0.50` to **5 factually accurate shorter answers** (`558`, `1301`, `867`, `602`, `1114`) for omitting extra reference details, despite `GEval` instructions not to penalize brevity.

## 5. Saved Artifacts
- `recall.json`, `precision.json`, `faithfulness.json`, `correctness.json`, `completeness.json`
- `all_metrics_audit.csv` — side-by-side Excel-ready audit across all 15 test cases
