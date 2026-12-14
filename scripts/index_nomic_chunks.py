"""Chunk RAGBench subsets and embed with Ollama nomic-embed-text."""

import argparse
import hashlib
import json
import pathlib
import re
import time
import chromadb
import httpx
import pandas as pd

ROOT = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag")
SUBSETS_DIR = ROOT / "data" / "subsets"
CHROMA_DIR = ROOT / "chroma_db"
OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
BATCH_SIZE = 32


def make_doc_id(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text on sentence/paragraph boundaries with sentence-level overlap."""
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0

    for sent in sentences:
        # Fallback if a single sentence is longer than chunk_size
        if len(sent) > chunk_size:
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            for i in range(0, len(sent), max(1, chunk_size - overlap)):
                piece = sent[i : i + chunk_size].strip()
                if piece:
                    chunks.append(piece)
            continue

        added = len(sent) + (1 if cur else 0)
        if cur and cur_len + added > chunk_size:
            chunks.append(" ".join(cur))
            # Carry trailing sentences up to ~overlap chars
            keep: list[str] = []
            keep_len = 0
            for prev in reversed(cur):
                if keep_len + len(prev) + (1 if keep else 0) > overlap:
                    break
                keep.insert(0, prev)
                keep_len += len(prev) + (1 if len(keep) > 1 else 0)
            cur = keep
            cur_len = sum(len(x) for x in cur) + max(0, len(cur) - 1)

        cur.append(sent)
        cur_len += len(sent) + (1 if len(cur) > 1 else 0)

    if cur:
        chunks.append(" ".join(cur))
    return chunks


def ollama_embed(texts: list[str]) -> list[list[float]]:
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": texts},
        )
        resp.raise_for_status()
        return resp.json()["embeddings"]


def load_chunks(chunk_size: int, overlap: int, domain_filter: str | None = None) -> list[dict]:
    files = [
        SUBSETS_DIR / "ragbench_all_train.csv",
        SUBSETS_DIR / "ragbench_all_test.csv",
    ]
    seen_docs: set[tuple[str, str]] = set()
    records: list[dict] = []

    for path in files:
        df = pd.read_csv(path)
        if domain_filter:
            df = df[df["domain"] == domain_filter]
        for _, row in df.iterrows():
            domain = str(row["domain"])
            for raw in json.loads(row["documents"]):
                cleaned = str(raw).strip()
                if not cleaned:
                    continue
                doc_id = make_doc_id(cleaned)
                key = (domain, doc_id)
                if key in seen_docs:
                    continue
                seen_docs.add(key)
                for idx, ch in enumerate(chunk_text(cleaned, chunk_size, overlap)):
                    records.append(
                        {
                            "chroma_id": f"{domain}_{doc_id[:16]}_{idx}",
                            "doc_id": doc_id,
                            "source": domain,
                            "chunk_index": idx,
                            "text": ch,
                        }
                    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--domain", default=None, help="Optional domain filter (e.g., covidqa)")
    parser.add_argument("--collection", default=None, help="ChromaDB collection name")
    args = parser.parse_args()

    suffix = f"_{args.domain}" if args.domain else ""
    col_name = args.collection or f"exp_nomic_{args.chunk_size}_{args.chunk_overlap}{suffix}"

    chunks = load_chunks(args.chunk_size, args.chunk_overlap, domain_filter=args.domain)
    print(f"Prepared {len(chunks)} chunks (chunk_size={args.chunk_size}, overlap={args.chunk_overlap}, domain={args.domain or 'all'}).")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    existing = {c.name for c in client.list_collections()}
    if col_name in existing:
        client.delete_collection(col_name)

    collection = client.create_collection(
        name=col_name,
        metadata={
            "hnsw:space": "cosine",
            "embed_model": EMBED_MODEL,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap,
        },
    )

    t0 = time.perf_counter()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        prefixed = [f"search_document: {c['text']}" for c in batch]
        embeddings = ollama_embed(prefixed)
        collection.add(
            ids=[c["chroma_id"] for c in batch],
            documents=[c["text"] for c in batch],
            embeddings=embeddings,
            metadatas=[
                {
                    "doc_id": c["doc_id"],
                    "source": c["source"],
                    "chunk_index": c["chunk_index"],
                }
                for c in batch
            ],
        )
        print(f"  Indexed {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks...")

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s. Total chunks in '{col_name}': {collection.count()}")


if __name__ == "__main__":
    main()
