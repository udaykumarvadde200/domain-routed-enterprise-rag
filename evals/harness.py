"""Shared evaluation harness for independent per-metric DeepEval runs."""

import json
import math
import os
import pathlib
import re
import time
from collections import Counter

os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "240")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "480")

import chromadb
import httpx
import pandas as pd
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CSV = ROOT / "data" / "subsets" / "ragbench_all_train.csv"
DEFAULT_TEST_CSV = ROOT / "data" / "subsets" / "ragbench_all_test.csv"
CHROMA_DIR = pathlib.Path(os.getenv("CHROMA_DIR", str(ROOT / "chroma_db")))
EVAL_DIR = ROOT / "evaluation"

DEFAULT_COLLECTION = "exp_nomic_sent_600_120"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_RERANK = True
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TOP_K = 5
DEFAULT_FETCH_K = 15
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

SYSTEM_PROMPT = (
    "You are a strictly grounded assistant. Answer the user's question using ONLY the facts "
    "explicitly stated in the provided context.\n\n"
    "Rules:\n"
    "1. Do not use outside knowledge, assumptions, or extrapolation—even if a fact seems obvious or well-known.\n"
    "2. Do not infer details that are not directly supported by the text.\n"
    "3. Break the question into parts, check all passages for evidence, and answer every supported part "
    "(including stated consequences, conditions, and all listed objectives).\n"
    "4. Match every number, percentage, or statistic to its exact entity (country, group, metric, year).\n"
    "5. If only some parts are supported, answer those and state clearly what is missing. "
    "Abstain ONLY if no part of the question is supported.\n"
    "6. Keep your output short, precise, and accurate, and cite the exact passage ID (e.g., [Passage 1]) for every factual claim."
)

FINQA_SYSTEM_PROMPT = (
    "You answer financial questions using ONLY the passages provided.\n\n"
    "Rules:\n"
    "1. Use no outside knowledge or assumptions. Every fact and input number must appear in the passages.\n"
    "2. Before using a number, check its company, metric, year and unit. In tables, match the row label and column header.\n"
    "3. You may calculate (sum, difference, ratio, average, percent change) only from numbers in the passages. "
    "Show the formula with the values. Do not calculate if any input is missing.\n"
    "4. Do not explain causes, trends or significance unless the question asks and a passage states it.\n"
    "5. Answer every part of the question and nothing beyond it. Keep your output short, precise, and accurate.\n"
    '6. If a part cannot be answered, write "Not found in the passages: <missing item>". '
    "Never estimate. Do not treat a blank or dash as zero unless a passage says so.\n"
    "7. Cite the passage ID after each fact and input value, e.g. [Passage 1]. Cite only passages you actually used.\n\n"
    "Format:\n"
    "Answer: <direct answer with unit>\n"
    "Evidence: <values used, each with its citation>\n"
    "Calculation: <formula and result, only if needed>"
)


def load_goldens(
    csv_path: str | pathlib.Path = DEFAULT_TEST_CSV,
    limit: int | None = None,
    per_domain: int | None = None,
    domain: str | None = None,
    split: str | None = None,
) -> list[dict]:
    if split == "train":
        csv_path = DEFAULT_TRAIN_CSV
    elif split == "test":
        csv_path = DEFAULT_TEST_CSV
    df = pd.read_csv(csv_path)
    if domain is not None:
        df = df[df["domain"] == domain].reset_index(drop=True)
    if per_domain is not None:
        df = df.groupby("domain", sort=False).head(per_domain).reset_index(drop=True)
    elif limit is not None:
        df = df.head(limit)
    return [
        {
            "id": str(row.get("id", idx)),
            "domain": str(row["domain"]),
            "query": str(row["question"]),
            "ideal_answer": str(row["response"]),
            "answerable": bool(row["answerable"]) if "answerable" in df.columns and pd.notna(row["answerable"]) else True,
        }
        for idx, (_, row) in enumerate(df.iterrows())
    ]


class ChromaNomicRetriever:
    """Retriever backed by ChromaDB + Ollama nomic-embed-text, with optional reranking, domain filter, and BM25 hybrid."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        embed_model: str = DEFAULT_EMBED_MODEL,
        top_k: int = DEFAULT_TOP_K,
        rerank: bool = DEFAULT_RERANK,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        fetch_k: int = DEFAULT_FETCH_K,
        source_filter: str | None = None,
        hybrid: bool = False,
    ) -> None:
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.top_k = top_k
        self.rerank = rerank
        self.rerank_model = rerank_model
        self.fetch_k = fetch_k
        self.source_filter = source_filter
        self.hybrid = hybrid
        self._cross_encoder = None
        if self.rerank:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(self.rerank_model, local_files_only=True)

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_collection(name=collection_name)
        self._bm25_docs: list[str] = []
        self._bm25_ids: list[str] = []
        self._bm25_tfs: list[Counter] = []
        self._bm25_idf: dict[str, float] = {}
        self._bm25_avgdl: float = 1.0
        self.last_top_score: float | None = None
        if self.hybrid:
            self._init_bm25()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def _init_bm25(self) -> None:
        where = {"source": self.source_filter} if self.source_filter else None
        all_data = self.collection.get(where=where, include=["documents", "metadatas"])
        self._bm25_docs = all_data["documents"] or []
        self._bm25_ids = [str(m.get("doc_id", "")) for m in (all_data["metadatas"] or [])]
        df: Counter = Counter()
        lengths: list[int] = []
        for doc in self._bm25_docs:
            toks = self._tokenize(doc)
            lengths.append(len(toks))
            tf = Counter(toks)
            self._bm25_tfs.append(tf)
            for term in tf:
                df[term] += 1
        n_docs = max(len(self._bm25_docs), 1)
        self._bm25_avgdl = sum(lengths) / n_docs
        self._bm25_idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _bm25_top(self, query: str, n: int) -> list[tuple[str, str]]:
        q_toks = self._tokenize(query)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for idx, tf in enumerate(self._bm25_tfs):
            dl = sum(tf.values()) or 1
            s = 0.0
            for term in q_toks:
                if term not in tf:
                    continue
                f = tf[term]
                idf = self._bm25_idf.get(term, 0.0)
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._bm25_avgdl))
            if s > 0:
                scored.append((s, idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(self._bm25_docs[i], self._bm25_ids[i]) for _, i in scored[:n]]

    def _embed_query(self, text: str) -> list[float]:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{OLLAMA_BASE_URL}/api/embed",
                json={"model": self.embed_model, "input": [f"search_query: {text}"]},
            )
            resp.raise_for_status()
            return resp.json()["embeddings"][0]

    def invoke(self, query: str) -> list[str]:
        docs, _ = self.invoke_with_ids(query)
        return docs

    def invoke_with_ids(self, query: str) -> tuple[list[str], list[str]]:
        q_emb = self._embed_query(query)
        where = {"source": self.source_filter} if self.source_filter else None
        n_fetch = max(self.fetch_k, self.top_k) if (self.rerank or self.hybrid) else self.top_k
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=n_fetch,
            where=where,
            include=["documents", "metadatas"],
        )
        docs = res["documents"][0]
        doc_ids = [str(m.get("doc_id", "")) for m in res["metadatas"][0]]

        if self.hybrid:
            rrf_k = 60
            scores: dict[tuple[str, str], float] = {}
            for rank, (d, did) in enumerate(zip(docs, doc_ids), start=1):
                key = (d, did)
                scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (d, did) in enumerate(self._bm25_top(query, n_fetch), start=1):
                key = (d, did)
                scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[: self.top_k]
            docs = [k[0] for k, _ in fused]
            doc_ids = [k[1] for k, _ in fused]

        self.last_top_score = None
        if self._cross_encoder is not None and docs:
            pairs = [(query, d) for d in docs]
            scores_ce = self._cross_encoder.predict(pairs)
            ranked = sorted(
                zip(scores_ce, docs, doc_ids),
                key=lambda x: float(x[0]),
                reverse=True,
            )[: self.top_k]
            if ranked:
                self.last_top_score = float(ranked[0][0])
            docs = [d for _, d, _ in ranked]
            doc_ids = [did for _, _, did in ranked]

        return docs, doc_ids


def strip_citation_tags(text: str) -> str:
    """Remove inline [Passage N] / [Chunk N] tags before judging."""
    cleaned = re.sub(r"\[(?:Passage|Chunk)\s*\d+\]", "", text, flags=re.IGNORECASE)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def abstention_override(tc: LLMTestCase, g: dict) -> tuple[float, str] | None:
    """If the model abstained with INSUFFICIENT_CONTEXT, skip the judge and score by answerable flag."""
    if tc.actual_output.strip() == "INSUFFICIENT_CONTEXT":
        if g.get("answerable", True):
            return 0.0, "Abstained with INSUFFICIENT_CONTEXT on an answerable question (judge skipped)."
        return 1.0, "Correctly abstained with INSUFFICIENT_CONTEXT on an unanswerable question (judge skipped)."
    return None


def generate_answer(
    model: str,
    query: str,
    contexts: list[str],
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    joined = "\n\n---\n\n".join(f"[Passage {i+1}]\n{c}" for i, c in enumerate(contexts))
    num_ctx = 4096 if any(tag in model.lower() for tag in ("9b", "12b", "14b")) else 8192
    payload: dict = {
        "model": model,
        "stream": False,
        "options": {"num_ctx": num_ctx, "temperature": 0},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{joined}\n\nQuestion: {query}"},
        ],
    }
    if "qwen3" in model.lower():
        payload["think"] = False
    with httpx.Client(timeout=360.0) as client:
        resp = client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def build_judge(judge_model: str):
    if judge_model.startswith("gpt-"):
        return judge_model
    num_ctx = 4096 if "14b" in judge_model.lower() else 8192
    return OllamaModel(
        model=judge_model,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
        generation_kwargs={"num_ctx": num_ctx},
    )


def run_single_metric(
    metric_key: str,
    metric,
    test_cases: list[LLMTestCase],
    goldens: list[dict],
    threshold: float = 0.7,
    metadata: dict | None = None,
    override_fn=None,
    out_dir: str | pathlib.Path = EVAL_DIR,
) -> dict:
    """Measure one DeepEval metric row-by-row (no background thread deadlocks) and save JSON."""
    rows: list[dict] = []
    valid_scores: list[float] = []
    passed = 0
    errors = 0

    total = len(test_cases)
    print(f"\n=== Running {metric_key} (n={total}) ===", flush=True)

    for idx, (tc, g) in enumerate(zip(test_cases, goldens), start=1):
        t0 = time.perf_counter()
        score = None
        reason = None
        err = None
        try:
            override = override_fn(tc, g) if override_fn is not None else None
            if override is not None:
                score, reason = override
            else:
                metric.measure(tc)
                score = float(metric.score) if metric.score is not None else None
                reason = getattr(metric, "reason", None)
        except Exception as exc:
            err = str(exc)
            errors += 1

        dt = time.perf_counter() - t0
        if score is not None:
            valid_scores.append(score)
            if score >= threshold:
                passed += 1

        rows.append(
            {
                "id": g["id"],
                "domain": g["domain"],
                "question": tc.input,
                "expected_answer": tc.expected_output,
                "generated_answer": tc.actual_output,
                "retrieved_chunks": tc.retrieval_context,
                "retrieved_doc_ids": g.get("retrieved_doc_ids", []),
                "score": score,
                "passed": (score >= threshold) if score is not None else None,
                "reason": reason,
                "error": err,
                "seconds": round(dt, 2),
            }
        )
        status = f"score={score:.2f}" if score is not None else f"ERROR: {err[:60]}"
        print(f"  [{idx}/{total}] {g['domain']:<7} | {status} ({dt:.1f}s)", flush=True)

    summary = {
        "metric": metric_key,
        "n_total": total,
        "n_scored": len(valid_scores),
        "n_errors": errors,
        "avg_score": round(sum(valid_scores) / len(valid_scores), 4) if valid_scores else None,
        "pass_rate": round(passed / len(valid_scores), 4) if valid_scores else None,
        "metadata": metadata or {},
        "rows": rows,
    }

    target_dir = pathlib.Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{metric_key}.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"-> {metric_key}: avg_score={summary['avg_score']} | pass_rate={summary['pass_rate']} "
        f"| scored={summary['n_scored']}/{total} | saved: {out_path}",
        flush=True,
    )
    return summary
