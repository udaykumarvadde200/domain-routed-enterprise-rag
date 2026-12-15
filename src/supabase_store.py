"""Separate knowledge store for user-uploaded documents (Supabase pgvector + RLS, with local fallback)."""

import hashlib
import os
import chromadb
from dotenv import load_dotenv
import httpx

from evals.harness import CHROMA_DIR
from scripts.index_nomic_chunks import ollama_embed

load_dotenv()

SUPABASE_SCHEMA_SQL = """
-- Run once in Supabase SQL Editor for simple_rag (768-dim nomic-embed-text)
create extension if not exists vector with schema extensions;

create table if not exists public.user_documents (
  id bigserial primary key,
  user_id text not null,
  filename text not null,
  chunk_index int not null,
  content text not null,
  embedding extensions.vector(768) not null,
  created_at timestamptz not null default now()
);

create index if not exists idx_user_documents_user_id on public.user_documents(user_id);

alter table public.user_documents enable row level security;

drop policy if exists "user_documents_select_own" on public.user_documents;
create policy "user_documents_select_own" on public.user_documents
  for select to authenticated
  using ((select auth.uid())::text = user_id);

drop policy if exists "user_documents_insert_own" on public.user_documents;
create policy "user_documents_insert_own" on public.user_documents
  for insert to authenticated
  with check ((select auth.uid())::text = user_id);

drop policy if exists "user_documents_delete_own" on public.user_documents;
create policy "user_documents_delete_own" on public.user_documents
  for delete to authenticated
  using ((select auth.uid())::text = user_id);

create or replace function public.match_user_documents (
  query_embedding extensions.vector(768),
  p_user_id text,
  match_count int default 5
)
returns table (
  id bigint,
  filename text,
  chunk_index int,
  content text,
  similarity float
)
language sql
stable
security invoker
set search_path = public, extensions
as $$
  select
    ud.id,
    ud.filename,
    ud.chunk_index,
    ud.content,
    1 - (ud.embedding <=> query_embedding) as similarity
  from public.user_documents ud
  where ud.user_id = p_user_id
    and (select auth.uid())::text = p_user_id
  order by ud.embedding <=> query_embedding
  limit match_count;
$$;
""".strip()

LOCAL_UPLOAD_COLLECTION = "user_uploads"


def supabase_db_configured() -> bool:
    return bool(os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_ANON_KEY"))


def _supa_headers(user_token: str | None = None) -> dict[str, str]:
    api_key = os.environ["SUPABASE_ANON_KEY"]
    if not user_token:
        raise ValueError("User JWT is required for tenant-scoped Supabase requests.")
    return {
        "apikey": api_key,
        "Authorization": f"Bearer {user_token}",
        "Content-Type": "application/json",
    }


def upsert_user_chunks(
    user_id: str,
    filename: str,
    chunks: list[str],
    reset: bool = True,
    user_token: str | None = None,
) -> dict:
    embeddings = ollama_embed([f"search_document: {c}" for c in chunks])

    if supabase_db_configured():
        url = os.environ["SUPABASE_URL"].rstrip("/")
        headers = _supa_headers(user_token)
        if reset:
            del_resp = httpx.delete(
                f"{url}/rest/v1/user_documents?user_id=eq.{user_id}",
                headers=headers,
                timeout=20.0,
            )
            del_resp.raise_for_status()
        rows = [
            {
                "user_id": user_id,
                "filename": filename,
                "chunk_index": idx,
                "content": ch,
                "embedding": emb,
            }
            for idx, (ch, emb) in enumerate(zip(chunks, embeddings))
        ]
        ins_resp = httpx.post(
            f"{url}/rest/v1/user_documents",
            headers={**headers, "Prefer": "return=minimal"},
            json=rows,
            timeout=30.0,
        )
        ins_resp.raise_for_status()
        return {"backend": "supabase_pgvector", "filename": filename, "chunks_indexed": len(chunks), "total_chunks": len(chunks)}

    # Local ChromaDB fallback isolated from covidqa ('exp_nomic_sent_600_120')
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = {c.name for c in client.list_collections()}
    if LOCAL_UPLOAD_COLLECTION not in existing:
        collection = client.create_collection(name=LOCAL_UPLOAD_COLLECTION, metadata={"hnsw:space": "cosine"})
    else:
        collection = client.get_collection(LOCAL_UPLOAD_COLLECTION)
        if reset:
            collection.delete(where={"user_id": user_id})

    file_hash = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:12]
    ids = [f"{user_id}_{file_hash}_{i}" for i in range(len(chunks))]
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {"user_id": user_id, "doc_id": filename, "source": "user_upload", "chunk_index": i}
            for i in range(len(chunks))
        ],
    )
    user_count = len(collection.get(where={"user_id": user_id})["ids"])
    return {"backend": "chroma_local", "filename": filename, "chunks_indexed": len(chunks), "total_chunks": user_count}


def query_user_chunks(
    user_id: str,
    query: str,
    top_k: int = 5,
    user_token: str | None = None,
) -> tuple[list[str], list[str], float | None]:
    q_emb = ollama_embed([f"search_query: {query}"])[0]

    if supabase_db_configured():
        url = os.environ["SUPABASE_URL"].rstrip("/")
        resp = httpx.post(
            f"{url}/rest/v1/rpc/match_user_documents",
            headers=_supa_headers(user_token),
            json={"query_embedding": q_emb, "p_user_id": user_id, "match_count": top_k},
            timeout=20.0,
        )
        resp.raise_for_status()
        rows = resp.json() or []
        docs = [r["content"] for r in rows]
        doc_ids = [f"{r['filename']}#chunk{r['chunk_index']}" for r in rows]
        top_sim = float(rows[0]["similarity"]) if rows else None
        return docs, doc_ids, top_sim

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    existing = {c.name for c in client.list_collections()}
    if LOCAL_UPLOAD_COLLECTION not in existing:
        return [], [], None
    collection = client.get_collection(LOCAL_UPLOAD_COLLECTION)
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        where={"user_id": user_id},
        include=["documents", "metadatas", "distances"],
    )
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    doc_ids = [f"{m.get('doc_id', 'upload')}#chunk{m.get('chunk_index', 0)}" for m in metas]
    top_sim = (1.0 - float(dists[0])) if dists else None
    return docs, doc_ids, top_sim
