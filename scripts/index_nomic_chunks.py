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


def _parse_json_table(raw_text: str) -> list[list[str]] | None:
    """Parse a JSON-encoded 2D list (second JSON parse for FinQA table strings)."""
    s = raw_text.strip()
    if not (s.startswith("[[") and s.endswith("]]")):
        return None
    try:
        rows = json.loads(s)
    except Exception:
        return None
    if not isinstance(rows, list) or not rows or not all(isinstance(r, list) for r in rows):
        return None
    return [[str(c).replace("|", "/").replace("\n", " ").strip() for c in r] for r in rows]


def _format_table_rows(rows: list[list[str]]) -> tuple[str, list[str], list[str]]:
    """Format row 0 as header and each data row as `row label | col1: val1 | ...`."""
    width = max(len(r) for r in rows)
    if width == 0:
        return "", [], []
    padded = [r + [""] * (width - len(r)) for r in rows]
    header = padded[0]
    years = sorted({y for cell in header for y in re.findall(r"\b(19\d{2}|20[0-3]\d)\b", cell)})
    col_names = [c for c in header[1:] if c]
    header_line = ("Columns: " + " | ".join(col_names)) if col_names else ""
    formatted_rows: list[str] = []
    for r in padded[1:]:
        label = r[0] or "(row)"
        pairs = []
        for col_idx in range(1, width):
            col_h = header[col_idx]
            val = r[col_idx]
            pairs.append(f"{col_h}: {val}" if col_h else val)
        formatted_rows.append(" | ".join([label, *pairs]))
    return header_line, formatted_rows, years


def _recursive_split_text(
    text: str,
    chunk_size: int = 1200,
    overlap: int = 200,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "),
) -> list[str]:
    """Split text recursively on natural boundaries with character overlap."""
    text = re.sub(r"\r\n?", "\n", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    sep = ""
    for candidate in separators:
        if candidate in text:
            sep = candidate
            break

    parts = text.split(sep) if sep else list(text)
    chunks: list[str] = []
    cur = ""
    for part in parts:
        piece = (part + sep).strip() if sep.strip() else part
        if not piece:
            continue
        if len(piece) > chunk_size and sep:
            if cur:
                chunks.append(cur.strip())
                cur = ""
            next_seps = separators[separators.index(sep) + 1 :]
            chunks.extend(_recursive_split_text(piece, chunk_size, overlap, next_seps))
            continue
        candidate_str = f"{cur} {piece}".strip() if cur else piece
        if len(candidate_str) <= chunk_size:
            cur = candidate_str
        else:
            if cur:
                chunks.append(cur.strip())
                if overlap > 0:
                    tail = cur[-overlap:].lstrip()
                    cur = f"{tail} {piece}".strip() if len(tail) + len(piece) + 1 <= chunk_size else piece
                else:
                    cur = piece
            else:
                cur = piece
    if cur:
        chunks.append(cur.strip())
    return chunks


def _last_sentence(text: str) -> str:
    """Return the last non-empty sentence/line (used as table title/units caption)."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= 350:
        return cleaned
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    return sents[-1] if sents else cleaned[-300:]


def chunk_finqa_elements(
    raw_docs: list[str],
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[tuple[str, str, list[str]]]:
    """Chunk FinQA document elements into (text, chunk_type, years) preserving tables, captions, and footnotes."""
    parsed_tables = [_parse_json_table(el) for el in raw_docs]
    consumed = [False] * len(raw_docs)
    output: list[tuple[str, str, list[str]]] = []

    for i, el in enumerate(raw_docs):
        if consumed[i]:
            continue
        tbl = parsed_tables[i]
        if tbl is not None:
            caption = ""
            if i > 0 and parsed_tables[i - 1] is None:
                caption = _last_sentence(raw_docs[i - 1])
                if len(raw_docs[i - 1].strip()) <= 350 and not consumed[i - 1]:
                    # Remove standalone tiny caption chunk emitted on previous step if we absorbed it
                    if output and output[-1][0] == raw_docs[i - 1].strip() and output[-1][1] == "text":
                        output.pop()

            header_line, formatted_rows, years = _format_table_rows(tbl)
            prefix_lines = [p for p in (caption, header_line) if p]
            prefix = "\n".join(prefix_lines)

            # Split table only between rows, repeating caption + header on every chunk
            table_chunks: list[str] = []
            cur_rows: list[str] = []
            cur_len = len(prefix)
            for row_str in formatted_rows:
                add_len = len(row_str) + (1 if (prefix or cur_rows) else 0)
                if cur_rows and cur_len + add_len > chunk_size:
                    table_chunks.append("\n".join([*prefix_lines, *cur_rows]))
                    cur_rows = [row_str]
                    cur_len = len(prefix) + (1 if prefix else 0) + len(row_str)
                else:
                    cur_rows.append(row_str)
                    cur_len += add_len
            if cur_rows or not table_chunks:
                table_chunks.append("\n".join([*prefix_lines, *cur_rows]) if prefix_lines else "\n".join(cur_rows))

            # Attach following footnote/text to the last table chunk if it fits within chunk_size
            if i + 1 < len(raw_docs) and parsed_tables[i + 1] is None:
                next_txt = re.sub(r"\s+", " ", raw_docs[i + 1]).strip()
                if next_txt and len(table_chunks[-1]) + 1 + len(next_txt) <= chunk_size:
                    table_chunks[-1] = f"{table_chunks[-1]}\n{next_txt}"
                    consumed[i + 1] = True

            for tc in table_chunks:
                output.append((tc, "table", years))
        else:
            for txt_chunk in _recursive_split_text(el, chunk_size=chunk_size, overlap=overlap):
                output.append((txt_chunk, "text", []))
    return output


def chunk_text_table_aware(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    """Split a single text or JSON-encoded table string at sentence/table boundaries."""
    tbl = _parse_json_table(text)
    if tbl is not None:
        return [ch for ch, _, _ in chunk_finqa_elements([text], chunk_size=chunk_size, overlap=overlap)]
    return _recursive_split_text(text, chunk_size=chunk_size, overlap=overlap)


def load_chunks(chunk_size: int, overlap: int, domain_filter: str | None = None, table_aware: bool = False) -> list[dict]:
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
            row_id = str(row.get("id", ""))
            raw_docs = [str(r).strip() for r in json.loads(row["documents"]) if str(r).strip()]
            if table_aware:
                doc_id = make_doc_id("\n".join(raw_docs))
                key = (domain, doc_id)
                if key in seen_docs:
                    continue
                seen_docs.add(key)
                for idx, (ch, chunk_type, years) in enumerate(chunk_finqa_elements(raw_docs, chunk_size, overlap)):
                    meta = {
                        "doc_id": doc_id,
                        "source": domain,
                        "chunk_index": idx,
                        "row_id": row_id,
                        "chunk_type": chunk_type,
                    }
                    if years:
                        meta["year"] = ",".join(years)
                    records.append(
                        {
                            "chroma_id": f"{domain}_{doc_id[:16]}_{idx}",
                            "doc_id": doc_id,
                            "source": domain,
                            "chunk_index": idx,
                            "text": ch,
                            "metadata": meta,
                        }
                    )
            else:
                for cleaned in raw_docs:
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
    parser.add_argument("--table-aware", action="store_true", help="Preserve tables and repeat headers")
    args = parser.parse_args()

    suffix = f"_{args.domain}" if args.domain else ""
    col_name = args.collection or f"exp_nomic_{args.chunk_size}_{args.chunk_overlap}{suffix}"

    chunks = load_chunks(args.chunk_size, args.chunk_overlap, domain_filter=args.domain, table_aware=args.table_aware)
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
                c.get(
                    "metadata",
                    {
                        "doc_id": c["doc_id"],
                        "source": c["source"],
                        "chunk_index": c["chunk_index"],
                    },
                )
                for c in batch
            ],
        )
        print(f"  Indexed {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} chunks...")

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s. Total chunks in '{col_name}': {collection.count()}")


if __name__ == "__main__":
    main()
