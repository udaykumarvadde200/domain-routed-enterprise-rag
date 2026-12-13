"""Independent evaluation: Contextual Precision (Precision@K)."""

import argparse
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv

from evals.harness import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
    DEFAULT_TEST_CSV,
    ChromaNomicRetriever,
    build_judge,
    load_goldens,
    print_summary,
    summarize_by_metric,
)

load_dotenv()

THRESHOLD = 0.7
TOP_K = 5


def run(
    retriever,
    judge_model: str = "qwen2.5:3b",
    limit: int | None = None,
    chunk_size: int = 400,
    chunk_overlap: int = 80,
):
    goldens = load_goldens(DEFAULT_TEST_CSV, limit=limit)

    test_cases = []
    for g in goldens:
        retrieval_context = retriever.invoke(g["query"])
        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    metrics = [
        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=build_judge(judge_model),
            include_reason=True,
        ),
    ]

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        cache_config=CacheConfig(use_cache=False, write_cache=False),
        hyperparameters={
            "metric": "contextual_precision",
            "collection": retriever.collection_name,
            "embedding_model": DEFAULT_EMBED_MODEL,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": retriever.top_k,
            "judge_model": judge_model,
            "golden_set": str(DEFAULT_TEST_CSV),
        },
    )
    return summarize_by_metric(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--chunk-overlap", type=int, default=80)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--judge-model", default="qwen2.5:3b")
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()
    retriever = ChromaNomicRetriever(collection_name=args.collection, top_k=args.top_k)
    print_summary(
        "precision",
        run(
            retriever,
            judge_model=args.judge_model,
            limit=args.limit,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        ),
    )


if __name__ == "__main__":
    main()
