"""Independent evaluation: Contextual Precision (Precision@K)."""

import argparse
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from evals.harness import (
    DEFAULT_COLLECTION,
    DEFAULT_RERANK_MODEL,
    DEFAULT_TEST_CSV,
    DEFAULT_TOP_K,
    EVAL_DIR,
    ChromaNomicRetriever,
    build_judge,
    load_goldens,
    run_single_metric,
)

load_dotenv()
THRESHOLD = 0.7


def run(
    retriever: ChromaNomicRetriever,
    judge_model: str = "qwen2.5:7b",
    limit: int | None = None,
    per_domain: int | None = None,
    domain: str | None = None,
    split: str = "test",
    out_name: str = "precision",
    out_dir: str = str(EVAL_DIR),
) -> dict:
    goldens = load_goldens(DEFAULT_TEST_CSV, limit=limit, per_domain=per_domain, domain=domain, split=split)
    test_cases = [
        LLMTestCase(
            input=g["query"],
            expected_output=g["ideal_answer"],
            retrieval_context=retriever.invoke(g["query"]),
            actual_output="(generator not evaluated in this run)",
        )
        for g in goldens
    ]
    metric = ContextualPrecisionMetric(
        threshold=THRESHOLD,
        model=build_judge(judge_model),
        include_reason=True,
    )
    return run_single_metric(
        out_name,
        metric,
        test_cases,
        goldens,
        threshold=THRESHOLD,
        out_dir=out_dir,
        metadata={
            "collection": retriever.collection_name,
            "top_k": retriever.top_k,
            "rerank": retriever.rerank,
            "rerank_model": retriever.rerank_model if retriever.rerank else None,
            "fetch_k": retriever.fetch_k,
            "source_filter": retriever.source_filter,
            "hybrid": retriever.hybrid,
            "judge_model": judge_model,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--judge-model", default="qwen2.5:7b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--per-domain", type=int, default=None)
    parser.add_argument("--domain", default=None)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--fetch-k", type=int, default=5)
    parser.add_argument("--source-filter", default=None)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--out-name", default="precision")
    parser.add_argument("--out-dir", default=str(EVAL_DIR))
    args = parser.parse_args()
    retriever = ChromaNomicRetriever(
        collection_name=args.collection,
        top_k=args.top_k,
        rerank=not args.no_rerank,
        rerank_model=args.rerank_model,
        fetch_k=args.fetch_k,
        source_filter=args.source_filter,
        hybrid=args.hybrid,
    )
    run(
        retriever,
        judge_model=args.judge_model,
        limit=args.limit,
        per_domain=args.per_domain,
        domain=args.domain,
        split=args.split,
        out_name=args.out_name,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
