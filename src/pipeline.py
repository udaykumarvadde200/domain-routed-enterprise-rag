"""End-to-end Enterprise RAG pipeline with optional 1-retry completeness check + multi-query."""

from dataclasses import dataclass, field
import json
import logging
import re
import httpx

logger = logging.getLogger(__name__)

from evals.harness import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
    DEFAULT_FETCH_K,
    DEFAULT_RERANK,
    DEFAULT_RERANK_MODEL,
    DEFAULT_TOP_K,
    OLLAMA_BASE_URL,
    SYSTEM_PROMPT,
    ChromaNomicRetriever,
    generate_answer,
)

CHECKER_PROMPT = (
    "You check whether an answer addresses every part of a user's question.\n"
    "Given the Question and Initial Answer, return ONLY valid JSON with keys:\n"
    '  "complete": true or false,\n'
    '  "follow_up_queries": [1 or 2 short search queries for any missing parts, or [] if complete]\n'
    "Mark complete=false ONLY if a clear sub-question, condition, comparison, or aspect of the question "
    "was not answered or the answer says information is missing for part of it."
)


@dataclass
class RAGResult:
    query: str
    answer: str
    contexts: list[str]
    doc_ids: list[str]
    retried: bool = False
    follow_up_queries: list[str] = field(default_factory=list)


def _check_completeness(checker_model: str, query: str, answer: str) -> tuple[bool, list[str]]:
    """Ask a fast small model if all parts of the question were answered; suggest follow-up queries if not."""
    prompt = f"Question: {query}\n\nInitial Answer: {answer}"
    try:
        payload: dict = {
            "model": checker_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_ctx": 2048},
            "messages": [
                {"role": "system", "content": CHECKER_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        if "qwen3" in checker_model.lower():
            payload["think"] = False
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{OLLAMA_BASE_URL}/api/chat", json=payload)
            resp.raise_for_status()
            raw = resp.json()["message"]["content"].strip()
        data = json.loads(raw)
        is_complete = bool(data.get("complete", True))
        queries = [str(q).strip() for q in (data.get("follow_up_queries") or []) if str(q).strip()][:2]
        return is_complete, queries
    except Exception as exc:
        logger.warning("Completeness checker failed (%s); falling back to initial answer.", exc)
        return True, []


class EnterpriseRAGPipeline:
    """Connects ChromaNomicRetriever (with reranker) to grounded Ollama generation + Self-RAG completeness loop."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        embed_model: str = DEFAULT_EMBED_MODEL,
        gen_model: str = "qwen2.5:7b",
        checker_model: str = "qwen2.5:3b",
        enable_retry: bool = True,
        max_retries: int = 1,
        top_k: int = DEFAULT_TOP_K,
        rerank: bool = DEFAULT_RERANK,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        fetch_k: int = DEFAULT_FETCH_K,
        source_filter: str | None = None,
        hybrid: bool = False,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.gen_model = gen_model
        self.checker_model = checker_model
        self.enable_retry = enable_retry
        self.max_retries = max(0, min(max_retries, 4))
        self.system_prompt = system_prompt
        self.retriever = ChromaNomicRetriever(
            collection_name=collection_name,
            embed_model=embed_model,
            top_k=top_k,
            rerank=rerank,
            rerank_model=rerank_model,
            fetch_k=fetch_k,
            source_filter=source_filter,
            hybrid=hybrid,
        )

    def ask(
        self,
        query: str,
        precomputed: tuple[list[str], list[str]] | None = None,
    ) -> RAGResult:
        if precomputed is not None:
            contexts, doc_ids = precomputed
        else:
            contexts, doc_ids = self.retriever.invoke_with_ids(query)
        answer = generate_answer(
            model=self.gen_model,
            query=query,
            contexts=contexts,
            system_prompt=self.system_prompt,
        )

        if not self.enable_retry or self.max_retries == 0:
            return RAGResult(query=query, answer=answer, contexts=contexts, doc_ids=doc_ids)

        seen_texts = set(contexts)
        merged_ctx = list(contexts)
        merged_ids = list(doc_ids)
        all_follow_ups: list[str] = []
        retried = False
        max_ctx_cap = self.retriever.top_k + 5

        for _ in range(self.max_retries):
            is_complete, follow_ups = _check_completeness(self.checker_model, query, answer)
            if is_complete or not follow_ups:
                break

            retried = True
            all_follow_ups.extend(follow_ups)
            prev_len = len(merged_ctx)

            for fq in follow_ups:
                extra_ctx, extra_ids = self.retriever.invoke_with_ids(fq)
                for c, did in zip(extra_ctx, extra_ids):
                    if c not in seen_texts:
                        seen_texts.add(c)
                        merged_ctx.append(c)
                        merged_ids.append(did)
                        if len(merged_ctx) >= max_ctx_cap:
                            break
                if len(merged_ctx) >= max_ctx_cap:
                    break

            if len(merged_ctx) == prev_len:
                break

            answer = generate_answer(
                model=self.gen_model,
                query=query,
                contexts=merged_ctx,
                system_prompt=self.system_prompt,
            )

        return RAGResult(
            query=query,
            answer=answer,
            contexts=merged_ctx,
            doc_ids=merged_ids,
            retried=retried,
            follow_up_queries=all_follow_ups,
        )
