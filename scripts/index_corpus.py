"""Index unique RAGBench passages from data/subsets into a single ChromaDB collection."""

import hashlib
import json
import os
import pathlib
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from sentence_transformers import SentenceTransformer
import pandas as pd

ROOT = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag")
SUBSETS_DIR = ROOT / "data" / "subsets"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "enterprise_ragbench"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def make_doc_id(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def load_unique_passages() -> list[dict]:
    files = [
        SUBSETS_DIR / "ragbench_all_train.csv",
        SUBSETS_DIR / "ragbench_all_test.csv",
    ]
    seen: dict[tuple[str, str], dict] = {}
    for path in files:
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            domain = str(row["domain"])
            docs = json.loads(row["documents"])
            for text in docs:
                cleaned = str(text).strip()
                if not cleaned:
                    continue
                doc_id = make_doc_id(cleaned)
                key = (domain, doc_id)
                if key not in seen:
                    seen[key] = {
                        "chroma_id": f"{domain}_{doc_id[:24]}",
                        "doc_id": doc_id,
                        "source": domain,
                        "text": cleaned,
                    }
    return list(seen.values())


def main() -> None:
    passages = load_unique_passages()
    print(f"Loaded {len(passages)} unique (domain, passage) records to embed.")

    print(f"Loading local embedding model: {EMBED_MODEL}...")
    model = SentenceTransformer(EMBED_MODEL, local_files_only=True)

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    existing = {c.name for c in client.list_collections()}
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embed_model": EMBED_MODEL},
    )

    texts = [p["text"] for p in passages]
    t0 = time.perf_counter()
    print("Encoding passages...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).tolist()

    batch_size = 100
    for i in range(0, len(passages), batch_size):
        batch = passages[i : i + batch_size]
        batch_emb = embeddings[i : i + batch_size]
        collection.add(
            ids=[p["chroma_id"] for p in batch],
            documents=[p["text"] for p in batch],
            embeddings=batch_emb,
            metadatas=[
                {"doc_id": p["doc_id"], "source": p["source"], "char_len": len(p["text"])}
                for p in batch
            ],
        )
        print(f"  Indexed {min(i + batch_size, len(passages))}/{len(passages)} passages...")

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s. Total chunks in '{COLLECTION_NAME}': {collection.count()}")


if __name__ == "__main__":
    main()
