"""Overnight local-only RAG experiment sweep orchestrating the 5 separate metric files in evals/."""

import hashlib
import json
import os
import pathlib
import re
import sys
import time

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import chromadb
import httpx
import pandas as pd

ROOT = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals import (
    eval_completeness,
    eval_correctness,
    eval_faithfulness,
    eval_precision,
    eval_recall,
)
from evals.harness import ChromaNomicRetriever

SUBSETS_DIR = ROOT / "data" / "subsets"
TEST_CSV = SUBSETS_DIR / "ragbench_all_test.csv"
CHROMA_DIR = ROOT / "chroma_db"
OUT_DIR = ROOT / "evaluation" / "experiments"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
JUDGE_MODEL = "qwen2.5:3b"

BASELINE_RECALL5 = 0.7544
BASELINE_MRR5 = 0.7044

CHUNK_CONFIGS = [(400, 80), (600, 120), (800, 150), (1000, 200)]
TOP_K_VALUES = [3, 5, 8]
GEN_MODELS = ["llama3.2:3b", "qwen2.5:3b"]
SYSTEM_PROMPTS = {
    "strict": (
        "You are an enterprise assistant. Answer the question using ONLY the provided context. "
        "If the context does not contain the answer, say you do not have enough information."
    ),
    "cited_concise": (
        "Answer concisely and factually using ONLY the provided context. "
        "Cite the passage number inline like [Passage 1] for every claim. "
        "If not supported by context, say you do not have enough information."
    ),
    "step_by_step": (
        "You are an analytical enterprise assistant. Read the context carefully, reason step by step "
        "to verify exact facts, numbers, or technical terms, then give a clear final answer using ONLY "
        "the provided context."
    ),
}


def make_doc_id(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            boundary = max(
                text.rfind("\n\n", start + chunk_size // 2, end),
                text.rfind("\n", start + chunk_size // 2, end),
                text.rfind(" ", start + chunk_size // 2, end),
            )
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def ollama_embed(texts: list[str]) -> list[list[float]]:
    with httpx.Client(timeout=180.0) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": texts},
        )
        resp.raise_for_status()
        return resp.json()["embeddings"]


def gold_doc_ids(row: pd.Series) -> set[str]:
    docs = json.loads(row["documents"])
    keys = json.loads(row["all_relevant_sentence_keys"])
    indices = {
        int(m.group(1))
        for k in keys
        if (m := re.match(r"^(\d+)", str(k).strip())) and 0 <= int(m.group(1)) < len(docs)
    }
    return {make_doc_id(docs[i]) for i in indices}


def dedupe_doc_ids(metas: list[dict], k: int) -> list[str]:
    seen, out_ids = set(), []
    for meta in metas:
        did = meta["doc_id"]
        if did in seen:
            continue
        seen.add(did)
        out_ids.append(did)
        if len(out_ids) == k:
            break
    return out_ids


def ensure_indexed(client, chunk_size: int, overlap: int) -> str:
    col_name = f"exp_nomic_{chunk_size}_{overlap}"
    existing = {c.name for c in client.list_collections()}
    if col_name in existing:
        col = client.get_collection(col_name)
        if col.count() > 0:
            print(f"[SKIP] Collection '{col_name}' already exists ({col.count()} chunks).")
            return col_name

    if (chunk_size, overlap) == (400, 80) and "enterprise_ragbench_nomic_400_80" in existing:
        col = client.get_collection("enterprise_ragbench_nomic_400_80")
        if col.count() > 0:
            print(f"[REUSE] Using existing 'enterprise_ragbench_nomic_400_80' ({col.count()} chunks).")
            return "enterprise_ragbench_nomic_400_80"

    print(f"\n[INDEX] Building '{col_name}' (chunk_size={chunk_size}, overlap={overlap})...")
    seen_docs: set[tuple[str, str]] = set()
    records: list[dict] = []
    for path in (SUBSETS_DIR / "ragbench_all_train.csv", SUBSETS_DIR / "ragbench_all_test.csv"):
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            domain = str(row["domain"])
            for raw in json.loads(row["documents"]):
                cleaned = str(raw).strip()
                if not cleaned:
                    continue
                doc_id = make_doc_id(cleaned)
                if (domain, doc_id) in seen_docs:
                    continue
                seen_docs.add((domain, doc_id))
                for idx, piece in enumerate(chunk_text(cleaned, chunk_size, overlap)):
                    records.append(
                        {
                            "id": f"{domain}_{doc_id[:16]}_{idx}",
                            "doc_id": doc_id,
                            "source": domain,
                            "text": piece,
                        }
                    )

    col = client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})
    t0 = time.perf_counter()
    batch_size = 32
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        embs = ollama_embed([f"search_document: {r['text']}" for r in batch])
        col.add(
            ids=[r["id"] for r in batch],
            documents=[r["text"] for r in batch],
            embeddings=embs,
            metadatas=[{"doc_id": r["doc_id"], "source": r["source"]} for r in batch],
        )
    print(f"[INDEX] Done '{col_name}': {col.count()} chunks in {time.perf_counter()-t0:.1f}s.")
    return col_name


def eval_deterministic(col, df: pd.DataFrame, q_embs: list[list[float]], k: int) -> dict:
    recalls, precisions, hits, mrrs = [], [], [], []
    per_domain: dict[str, list[float]] = {}
    for (_, row), q_emb in zip(df.iterrows(), q_embs):
        gold = gold_doc_ids(row)
        if not gold:
            continue
        res = col.query(query_embeddings=[q_emb], n_results=max(k * 5, 25), include=["metadatas"])
        top_ids = dedupe_doc_ids(res["metadatas"][0], k)
        overlap = len(set(top_ids) & gold)
        r = overlap / len(gold)
        recalls.append(r)
        precisions.append(overlap / max(len(top_ids), 1))
        hits.append(1.0 if overlap > 0 else 0.0)
        mrrs.append(next((1.0 / rank for rank, rid in enumerate(top_ids, 1) if rid in gold), 0.0))
        per_domain.setdefault(str(row["domain"]), []).append(r)

    return {
        "k": k,
        "recall": round(sum(recalls) / len(recalls), 4),
        "precision": round(sum(precisions) / len(precisions), 4),
        "hit": round(sum(hits) / len(hits), 4),
        "mrr": round(sum(mrrs) / len(mrrs), 4),
        "per_domain_recall": {d: round(sum(v) / len(v), 4) for d, v in sorted(per_domain.items())},
    }


def extract_avg(summary_dict: dict) -> float | None:
    for stats in summary_dict.values():
        return stats.get("avg_score")
    return None


def main() -> None:
    df = pd.read_csv(TEST_CSV)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    print("Embedding 45 test queries once with nomic-embed-text...")
    q_embs = ollama_embed([f"search_query: {q}" for q in df["question"].astype(str).tolist()])

    # Phase 1: Fast deterministic retrieval sweep across all chunk sizes x top-K
    det_results = []
    for cs, ov in CHUNK_CONFIGS:
        col_name = ensure_indexed(client, cs, ov)
        col = client.get_collection(col_name)
        for k in TOP_K_VALUES:
            stats = eval_deterministic(col, df, q_embs, k)
            entry = {"collection": col_name, "chunk_size": cs, "overlap": ov, **stats}
            det_results.append(entry)
            print(
                f"[DET] {cs}/{ov} K={k} | R@K={stats['recall']:.4f} P@K={stats['precision']:.4f} "
                f"MRR={stats['mrr']:.4f} | {stats['per_domain_recall']}"
            )

    (OUT_DIR / "retrieval_sweep.json").write_text(json.dumps(det_results, indent=2), encoding="utf-8")

    # Shortlist top 2 unique (chunk_size, overlap) configs
    ranked = sorted(det_results, key=lambda x: (x["recall"], x["mrr"]), reverse=True)
    top2, seen_pairs = [], set()
    for r in ranked:
        pair = (r["chunk_size"], r["overlap"])
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            top2.append(r)
        if len(top2) == 2:
            break

    print("\n=== Top 2 configs shortlisted for independent DeepEval metric files ===")
    for r in top2:
        print(f"  {r['collection']} K={r['k']} (Recall={r['recall']}, MRR={r['mrr']})")

    # Phase 2: Call each of the 5 SEPARATE metric files in evals/ independently
    deepeval_results = []
    for cfg in top2:
        cs, ov, k, col_name = cfg["chunk_size"], cfg["overlap"], cfg["k"], cfg["collection"]
        retriever = ChromaNomicRetriever(collection_name=col_name, embed_model=EMBED_MODEL, top_k=k)

        # Retriever-only metric files (run once per config)
        rec_file = OUT_DIR / f"ret_{cs}_{ov}_k{k}.json"
        if rec_file.exists():
            ret_scores = json.loads(rec_file.read_text(encoding="utf-8"))
        else:
            print(f"\n[EVAL] eval_recall.py -> {col_name} K={k}")
            r_sum = eval_recall.run(retriever, judge_model=JUDGE_MODEL, limit=len(df), chunk_size=cs, chunk_overlap=ov)
            print(f"[EVAL] eval_precision.py -> {col_name} K={k}")
            p_sum = eval_precision.run(retriever, judge_model=JUDGE_MODEL, limit=len(df), chunk_size=cs, chunk_overlap=ov)
            ret_scores = {"recall": extract_avg(r_sum), "precision": extract_avg(p_sum)}
            rec_file.write_text(json.dumps(ret_scores, indent=2), encoding="utf-8")

        # Generation metric files (run independently per model x prompt)
        for gen_model in GEN_MODELS:
            for prompt_name, sys_prompt in SYSTEM_PROMPTS.items():
                run_tag = f"{cs}_{ov}_k{k}_{re.sub(r'[^a-zA-Z0-9]+', '_', gen_model)}_{prompt_name}"
                out_file = OUT_DIR / f"de_{run_tag}.json"
                if out_file.exists():
                    print(f"[SKIP] Already completed {run_tag}")
                    deepeval_results.append(json.loads(out_file.read_text(encoding="utf-8")))
                    continue

                print(f"\n[EVAL] eval_faithfulness.py -> {run_tag}")
                f_sum = eval_faithfulness.run(retriever, gen_model=gen_model, judge_model=JUDGE_MODEL, limit=len(df), system_prompt=sys_prompt, chunk_size=cs, chunk_overlap=ov)
                print(f"[EVAL] eval_correctness.py -> {run_tag}")
                c_sum = eval_correctness.run(retriever, gen_model=gen_model, judge_model=JUDGE_MODEL, limit=len(df), system_prompt=sys_prompt, chunk_size=cs, chunk_overlap=ov)
                print(f"[EVAL] eval_completeness.py -> {run_tag}")
                m_sum = eval_completeness.run(retriever, gen_model=gen_model, judge_model=JUDGE_MODEL, limit=len(df), system_prompt=sys_prompt, chunk_size=cs, chunk_overlap=ov)

                rec = {
                    "run": run_tag,
                    "chunk_size": cs,
                    "overlap": ov,
                    "k": k,
                    "gen_model": gen_model,
                    "prompt": prompt_name,
                    "det_recall": cfg["recall"],
                    "det_mrr": cfg["mrr"],
                    "deepeval": {
                        "Contextual Recall": ret_scores["recall"],
                        "Contextual Precision": ret_scores["precision"],
                        "Faithfulness": extract_avg(f_sum),
                        "Correctness": extract_avg(c_sum),
                        "Completeness": extract_avg(m_sum),
                    },
                }
                out_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                deepeval_results.append(rec)
                print(f"[DONE] {run_tag}: {rec['deepeval']}")

    # Summary Markdown table
    lines = [
        "# Experiment Sweep Summary",
        "",
        f"Baseline (`all-MiniLM-L6-v2`, whole passage): `Recall@5 = {BASELINE_RECALL5}`, `MRR@5 = {BASELINE_MRR5}`",
        "",
        "## Phase 1: Deterministic Retrieval Sweep",
        "| Chunk/Overlap | K | Recall@K | Δ Recall vs Baseline | Precision@K | Hit@K | MRR@K | covidqa | finqa | techqa |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in det_results:
        dr = round(r["recall"] - BASELINE_RECALL5, 4)
        pd_r = r["per_domain_recall"]
        lines.append(
            f"| {r['chunk_size']}/{r['overlap']} | {r['k']} | {r['recall']:.4f} | {dr:+.4f} | "
            f"{r['precision']:.4f} | {r['hit']:.4f} | {r['mrr']:.4f} | "
            f"{pd_r.get('covidqa', 0):.4f} | {pd_r.get('finqa', 0):.4f} | {pd_r.get('techqa', 0):.4f} |"
        )

    lines += [
        "",
        "## Phase 2: DeepEval 5 Independent Metric Files (Top 2 Configs × 2 Models × 3 Prompts)",
        "| Config | Model | Prompt | Contextual Recall | Contextual Precision | Faithfulness | Correctness | Completeness |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in deepeval_results:
        de = r["deepeval"]
        lines.append(
            f"| {r['chunk_size']}/{r['overlap']} K={r['k']} | {r['gen_model']} | {r['prompt']} | "
            f"{de.get('Contextual Recall', '-')} | {de.get('Contextual Precision', '-')} | "
            f"{de.get('Faithfulness', '-')} | {de.get('Correctness', '-')} | {de.get('Completeness', '-')} |"
        )

    summary_md = OUT_DIR / "summary_table.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nALL DONE! Summary table saved to: {summary_md}")


if __name__ == "__main__":
    main()
