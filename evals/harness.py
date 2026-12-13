"""Shared evaluation harness for independent per-metric DeepEval runs."""

import json
import pathlib
from collections import defaultdict
import chromadb
import httpx
import pandas as pd
from deepeval.models import OllamaModel

ROOT = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag")
DEFAULT_TEST_CSV = ROOT / "data" / "subsets" / "ragbench_all_test.csv"
CHROMA_DIR = ROOT / "chroma_db"
DEFAULT_COLLECTION = "enterprise_ragbench_nomic_400_80"
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"

SYSTEM_PROMPT = (
    "You are an enterprise assistant. Answer the question using ONLY the provided context. "
    "If the context does not contain the answer, say you do not have enough information."
)


def load_goldens(csv_path: str | pathlib.Path = DEFAULT_TEST_CSV, limit: int | None = None) -> list[dict]:
    df = pd.read_csv(csv_path)
    if limit is not None:
        df = df.head(limit)
    return [
        {
            "id": str(row.get("id", idx)),
            "domain": str(row["domain"]),
            "query": str(row["question"]),
            "ideal_answer": str(row["response"]),
            "documents": json.loads(row["documents"]),
            "all_relevant_sentence_keys": json.loads(row["all_relevant_sentence_keys"]),
        }
        for idx, (_, row) in enumerate(df.iterrows())
    ]


class ChromaNomicRetriever:
    """Simple retriever backed by ChromaDB + Ollama nomic-embed-text."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        embed_model: str = DEFAULT_EMBED_MODEL,
        top_k: int = 5,
    ) -> None:
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.top_k = top_k
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = client.get_collection(name=collection_name)

    def _embed_query(self, text: str) -> list[float]:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{OLLAMA_BASE_URL}/api/embed",
                json={"model": self.embed_model, "input": [f"search_query: {text}"]},
            )
            resp.raise_for_status()
            return resp.json()["embeddings"][0]

    def invoke(self, query: str) -> list[str]:
        q_emb = self._embed_query(query)
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=self.top_k,
            include=["documents"],
        )
        return res["documents"][0]


def generate_answer(
    model: str,
    query: str,
    contexts: list[str],
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    joined = "\n\n---\n\n".join(f"[Passage {i+1}]\n{c}" for i, c in enumerate(contexts))
    user_prompt = f"Context:\n{joined}\n\nQuestion: {query}"
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def build_judge(judge_model: str):
    """Return a local OllamaModel (or pass through string names like 'gpt-4o-mini')."""
    if judge_model.startswith("gpt-"):
        return judge_model
    return OllamaModel(model=judge_model, base_url=OLLAMA_BASE_URL)


def summarize_by_metric(result) -> dict:
    scores: dict[str, list[float]] = defaultdict(list)
    passed: dict[str, list[bool]] = defaultdict(list)

    for tr in result.test_results:
        for md in tr.metrics_data or []:
            if md.score is not None:
                scores[md.name].append(float(md.score))
            if md.success is not None:
                passed[md.name].append(bool(md.success))

    summary = {}
    for name, vals in scores.items():
        p_vals = passed.get(name, [])
        summary[name] = {
            "n": len(vals),
            "avg_score": round(sum(vals) / len(vals), 4) if vals else None,
            "pass_rate": round(sum(p_vals) / len(p_vals), 4) if p_vals else None,
        }
    return summary


def print_summary(label: str, summary: dict) -> None:
    print(f"\n=== {label} ===")
    for metric_name, stats in summary.items():
        print(
            f"  {metric_name:<25} n={stats['n']:<3} "
            f"avg_score={stats['avg_score']} pass_rate={stats['pass_rate']}"
        )
