"""Evaluate retrieval (Recall@K, Hit@K, MRR): Unfiltered vs Oracle-Routed."""

import hashlib
import json
import os
import pathlib
import re

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from sentence_transformers import SentenceTransformer
import pandas as pd

ROOT = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag")
TEST_CSV = ROOT / "data" / "subsets" / "ragbench_all_test.csv"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "enterprise_ragbench"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K_VALUES = (1, 3, 5)


def make_doc_id(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def gold_doc_ids(row: pd.Series) -> set[str]:
    docs = json.loads(row["documents"])
    keys = json.loads(row["all_relevant_sentence_keys"])
    indices: set[int] = set()
    for k in keys:
        m = re.match(r"^(\d+)", str(k).strip())
        if m:
            idx = int(m.group(1))
            if 0 <= idx < len(docs):
                indices.add(idx)
    return {make_doc_id(docs[i]) for i in indices}


def evaluate(collection, questions: list[str], q_embs: list[list[float]], df: pd.DataFrame, routed: bool) -> dict:
    max_k = max(TOP_K_VALUES)
    metrics = {k: {"recall": [], "hit": []} for k in TOP_K_VALUES}
    mrrs: list[float] = []
    per_domain: dict[str, dict[str, list[float]]] = {}

    for (_, row), q_emb in zip(df.iterrows(), q_embs):
        domain = str(row["domain"])
        gold = gold_doc_ids(row)
        if not gold:
            continue

        where = {"source": domain} if routed else None
        res = collection.query(
            query_embeddings=[q_emb],
            n_results=max_k,
            where=where,
            include=["metadatas"],
        )
        retrieved_ids = [m["doc_id"] for m in res["metadatas"][0]]

        rr = 0.0
        for rank, rid in enumerate(retrieved_ids, start=1):
            if rid in gold:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

        per_domain.setdefault(domain, {"r5": [], "mrr": []})
        per_domain[domain]["mrr"].append(rr)

        for k in TOP_K_VALUES:
            top_ids = set(retrieved_ids[:k])
            overlap = len(top_ids & gold)
            recall = overlap / len(gold)
            hit = 1.0 if overlap > 0 else 0.0
            metrics[k]["recall"].append(recall)
            metrics[k]["hit"].append(hit)
            if k == 5:
                per_domain[domain]["r5"].append(recall)

    return {
        "n": len(mrrs),
        "mrr": round(sum(mrrs) / len(mrrs), 4),
        "by_k": {
            str(k): {
                "recall": round(sum(metrics[k]["recall"]) / len(metrics[k]["recall"]), 4),
                "hit": round(sum(metrics[k]["hit"]) / len(metrics[k]["hit"]), 4),
            }
            for k in TOP_K_VALUES
        },
        "per_domain": {
            d: {
                "recall@5": round(sum(vals["r5"]) / len(vals["r5"]), 4),
                "mrr": round(sum(vals["mrr"]) / len(vals["mrr"]), 4),
            }
            for d, vals in sorted(per_domain.items())
        },
    }


def print_summary(label: str, s: dict) -> None:
    print(f"\n=== {label} (n={s['n']}) ===")
    print(f"  MRR@{max(TOP_K_VALUES)}: {s['mrr']:.4f}")
    for k in TOP_K_VALUES:
        ks = str(k)
        print(f"  K={k}: Recall@{k}={s['by_k'][ks]['recall']:.4f} | Hit@{k}={s['by_k'][ks]['hit']:.4f}")
    print("  Per domain:")
    for d, vals in s["per_domain"].items():
        print(f"    {d:<8} Recall@5={vals['recall@5']:.4f} | MRR={vals['mrr']:.4f}")


def main() -> None:
    df = pd.read_csv(TEST_CSV)
    model = SentenceTransformer(EMBED_MODEL, local_files_only=True)
    questions = df["question"].astype(str).tolist()
    q_embs = model.encode(questions, normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)
    print(f"Evaluating on {len(df)} test questions against {collection.count()} indexed passages...")

    unfiltered = evaluate(collection, questions, q_embs, df, routed=False)
    routed = evaluate(collection, questions, q_embs, df, routed=True)

    print_summary("Baseline: Unfiltered (All 3 Domains)", unfiltered)
    print_summary("Upper Bound: Oracle-Routed (Filter by True Domain)", routed)

    out_path = ROOT / "evaluation" / "baseline_retrieval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"embed_model": EMBED_MODEL, "unfiltered": unfiltered, "oracle_routed": routed}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved metrics to: {out_path}")


if __name__ == "__main__":
    main()
