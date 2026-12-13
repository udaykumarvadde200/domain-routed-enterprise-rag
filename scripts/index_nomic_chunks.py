"""Chunk RAGBench subsets (400 chars / 80 overlap) and embed with Ollama nomic-embed-text."""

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
COLLECTION_NAME = "enterprise_ragbench_nomic_400_80"

OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
BATCH_SIZE = 32


def make_doc_id(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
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
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": texts},
        )
        resp.raise_for_status()
        return resp.json()["embeddings"]


def load_chunks() -> list[dict]:
    files = [
        SUBSETS_DIR / "ragbench_all_train.csv",
        SUBSETS_DIR / "ragbench_all_test.csv",
    ]
    seen_docs: set[tuple[str, str]] = set()
    records: list[dict] = []

    for path in files:
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            domain = str(row["domain"])
            docs = json.loads(row["documents"])
            for raw in docs:
                cleaned = str(raw).strip()
                if not cleaned:
                    continue
                doc_id = make_doc_id(cleaned)
                key = (domain, doc_id)
                if key in seen_docs:
                    continue
                seen_docs.add(key)
                for idx, ch in enumerate(chunk_text(cleaned)):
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
    chunks = load_chunks()
    print(f"Prepared {len(chunks)} chunks (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    existing = {c.name for c in client.list_collections()}
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "embed_model": EMBED_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        },
    )

    t0 = time.perf_counter()
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        # nomic-embed-text benefits from task prefix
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
    print(f"\nDone in {elapsed:.1f}s. Total chunks in '{COLLECTION_NAME}': {collection.count()}")


if __name__ == "__main__":
    main()
