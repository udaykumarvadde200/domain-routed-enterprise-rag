"""FastAPI backend with Supabase Auth Dependency Injection and separate Simple RAG / CovidQA stores."""

from collections import defaultdict, deque
import io
import time
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from pypdf import PdfReader

from evals.harness import SYSTEM_PROMPT, generate_answer
from scripts.index_nomic_chunks import chunk_text
from src.auth import (
    ROLE_CONFIG,
    AuthUser,
    DomainName,
    RoleName,
    get_current_user,
    login_user,
    require_upload_access,
    supabase_auth_configured,
)
from src.guardrails import (
    apply_output_guardrails,
    check_document_safety,
    check_input_guardrails,
    check_retrieval_confidence,
)
from src.pipeline import EnterpriseRAGPipeline
from src.supabase_store import query_user_chunks, supabase_db_configured, upsert_user_chunks

COVIDQA_COLLECTION = "exp_nomic_sent_600_120"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
AllowedGenModel = Literal["qwen2.5:7b", "qwen3.5:9b", "gemma3:12b"]
_PIPELINE_CACHE: dict[tuple[str, bool], EnterpriseRAGPipeline] = {}
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)


def _enforce_rate_limit(bucket_key: str, max_calls: int = 30, window_s: int = 60) -> None:
    now = time.monotonic()
    q = _RATE_BUCKETS[bucket_key]
    while q and now - q[0] > window_s:
        q.popleft()
    if len(q) >= max_calls:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait a minute and retry.")
    q.append(now)


def get_covidqa_pipeline(gen_model: str, enable_retry: bool) -> EnterpriseRAGPipeline:
    key = (gen_model, enable_retry)
    if key not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[key] = EnterpriseRAGPipeline(
            collection_name=COVIDQA_COLLECTION,
            gen_model=gen_model,
            enable_retry=enable_retry,
            max_retries=1,
            top_k=5,
            fetch_k=15,
            source_filter="covidqa",
            hybrid=True,
            system_prompt=SYSTEM_PROMPT,
        )
    return _PIPELINE_CACHE[key]


app = FastAPI(title="Domain-Routed Enterprise RAG API", version="2.0.0")


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=1)
    password: str = ""
    role: RoleName = "simple_user"


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    domain: DomainName | None = None
    gen_model: AllowedGenModel = "qwen2.5:7b"
    enable_retry: bool = False


class AskResponse(BaseModel):
    answer: str
    domain: str
    collection: str
    gen_model: str
    retried: bool
    follow_up_queries: list[str]
    doc_ids: list[str]
    contexts: list[str]
    latency_s: float
    blocked: bool = False
    guardrail_rule: str | None = None
    guardrail_warnings: list[str] = []
    top_rerank_score: float | None = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "roles": list(ROLE_CONFIG.keys()),
        "supabase_auth": supabase_auth_configured(),
        "supabase_db": supabase_db_configured(),
    }


@app.post("/login", response_model=AuthUser)
def login(req: LoginRequest) -> AuthUser:
    return login_user(email=req.email, password=req.password, role_hint=req.role)


def _extract_upload_text(filename: str, raw_bytes: bytes) -> str:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        return "\n\n".join(
            (page.extract_text() or "").strip()
            for page in reader.pages
            if (page.extract_text() or "").strip()
        )
    return raw_bytes.decode("utf-8", errors="ignore")


@app.post("/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    reset: bool = Form(True),
    user: AuthUser = Depends(require_upload_access),
) -> dict:
    _enforce_rate_limit(f"upload:{user.user_id}", max_calls=15, window_s=60)
    chunks_buf: list[bytes] = []
    total_bytes = 0
    while True:
        piece = await file.read(65536)
        if not piece:
            break
        total_bytes += len(piece)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File too large. Max allowed is 10 MB.")
        chunks_buf.append(piece)
    raw_bytes = b"".join(chunks_buf)
    text = _extract_upload_text(file.filename or "upload.txt", raw_bytes).strip()
    if not text:
        raise HTTPException(status_code=400, detail="Could not extract any text from the uploaded file.")

    doc_guard = check_document_safety(text)
    if not doc_guard.allowed:
        raise HTTPException(status_code=400, detail=doc_guard.reason)

    chunks = chunk_text(text, chunk_size=600, overlap=120)
    if not chunks:
        raise HTTPException(status_code=400, detail="Uploaded document produced 0 text chunks.")

    return upsert_user_chunks(
        user_id=user.user_id,
        filename=file.filename or "upload.txt",
        chunks=chunks,
        reset=reset,
        user_token=user.access_token,
    )


@app.post("/ask", response_model=AskResponse)
def ask(
    req: AskRequest,
    user: AuthUser = Depends(get_current_user),
) -> AskResponse:
    _enforce_rate_limit(f"ask:{user.user_id}", max_calls=30, window_s=60)
    target_domain = req.domain or user.default_domain
    if target_domain not in user.allowed_domains:
        raise HTTPException(
            status_code=403,
            detail=f"Access denied: role '{user.label}' cannot query domain '{target_domain}'.",
        )

    t0 = time.perf_counter()
    guard = check_input_guardrails(req.query, target_domain)
    if not guard.allowed:
        return AskResponse(
            answer=guard.reason or "Blocked by input guardrail.",
            domain=target_domain,
            collection="supabase_user_documents" if target_domain == "simple_rag" else COVIDQA_COLLECTION,
            gen_model=req.gen_model,
            retried=False,
            follow_up_queries=[],
            doc_ids=[],
            contexts=[],
            latency_s=round(time.perf_counter() - t0, 2),
            blocked=True,
            guardrail_rule=guard.rule,
        )

    query_text = req.query.strip()

    # Separate knowledge store for Simple RAG (user-uploaded documents via Supabase / isolated store)
    if target_domain == "simple_rag":
        docs, doc_ids, top_sim = query_user_chunks(
            user_id=user.user_id,
            query=query_text,
            top_k=5,
            user_token=user.access_token,
        )
        store_name = "supabase_pgvector" if supabase_db_configured() else "chroma_user_uploads"
        if not docs:
            return AskResponse(
                answer="No uploaded documents found for your account. Upload a file (.pdf, .txt, .md, .csv) in the sidebar first.",
                domain=target_domain,
                collection=store_name,
                gen_model=req.gen_model,
                retried=False,
                follow_up_queries=[],
                doc_ids=[],
                contexts=[],
                latency_s=round(time.perf_counter() - t0, 2),
                blocked=True,
                guardrail_rule="no_document_uploaded",
            )
        raw_answer = generate_answer(model=req.gen_model, query=query_text, contexts=docs, system_prompt=SYSTEM_PROMPT)
        clean_answer, warnings = apply_output_guardrails(raw_answer, docs)
        return AskResponse(
            answer=clean_answer,
            domain=target_domain,
            collection=store_name,
            gen_model=req.gen_model,
            retried=False,
            follow_up_queries=[],
            doc_ids=doc_ids,
            contexts=docs,
            latency_s=round(time.perf_counter() - t0, 2),
            blocked=False,
            guardrail_warnings=warnings,
            top_rerank_score=round(top_sim, 3) if top_sim is not None else None,
        )

    # Strict CovidQA Enterprise RAG pipeline (ChromaDB exp_nomic_sent_600_120)
    pipeline = get_covidqa_pipeline(req.gen_model, req.enable_retry)
    contexts, doc_ids = pipeline.retriever.invoke_with_ids(query_text)
    top_score = pipeline.retriever.last_top_score
    conf_guard = check_retrieval_confidence(top_score, target_domain)
    if not conf_guard.allowed:
        return AskResponse(
            answer=conf_guard.reason or "Blocked by semantic confidence guardrail.",
            domain=target_domain,
            collection=COVIDQA_COLLECTION,
            gen_model=req.gen_model,
            retried=False,
            follow_up_queries=[],
            doc_ids=doc_ids,
            contexts=contexts,
            latency_s=round(time.perf_counter() - t0, 2),
            blocked=True,
            guardrail_rule=conf_guard.rule,
            top_rerank_score=round(top_score, 2) if top_score is not None else None,
        )

    result = pipeline.ask(query_text, precomputed=(contexts, doc_ids))
    clean_answer, warnings = apply_output_guardrails(result.answer, result.contexts)
    return AskResponse(
        answer=clean_answer,
        domain=target_domain,
        collection=COVIDQA_COLLECTION,
        gen_model=req.gen_model,
        retried=result.retried,
        follow_up_queries=result.follow_up_queries,
        doc_ids=result.doc_ids,
        contexts=result.contexts,
        latency_s=round(time.perf_counter() - t0, 2),
        blocked=False,
        guardrail_warnings=warnings,
        top_rerank_score=round(top_score, 2) if top_score is not None else None,
    )
