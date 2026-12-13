"""Independent evaluation: Correctness (GEval, truth only — brevity is never penalized)."""

import argparse
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from dotenv import load_dotenv

from evals.harness import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
    DEFAULT_TEST_CSV,
    SYSTEM_PROMPT,
    ChromaNomicRetriever,
    build_judge,
    generate_answer,
    load_goldens,
    print_summary,
    summarize_by_metric,
)

load_dotenv()

THRESHOLD = 0.7
TOP_K = 5


def run(
    retriever,
    gen_model: str = "llama3.2:3b",
    judge_model: str = "qwen2.5:3b",
    limit: int | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    chunk_size: int = 400,
    chunk_overlap: int = 80,
):
    goldens = load_goldens(DEFAULT_TEST_CSV, limit=limit)

    test_cases = []
    for g in goldens:
        retrieval_context = retriever.invoke(g["query"])
        actual_output = generate_answer(gen_model, g["query"], retrieval_context, system_prompt=system_prompt)
        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=retrieval_context,
                actual_output=actual_output,
            )
        )

    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Compare only the factual claims in the actual output against the expected output.",
            "A claim is wrong only if it CONTRADICTS the expected output or is factually false. Judge truth, not completeness.",
            "A factually accurate answer must score at least 0.9 even if it is shorter or covers fewer points than the expected output.",
            "Do NOT deduct for brevity, missing elaboration, or omitted points --- omissions are not errors here.",
            "Additional correct information must NEVER lower the score.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="All stated claims are factually correct and consistent. No contradictions. Brevity is fine."),
            Rubric(score_range=(5, 8), expected_outcome="Mostly correct but one minor inaccuracy."),
            Rubric(score_range=(0, 4), expected_outcome="Contains a clear factual error or a claim that contradicts the expected output."),
        ],
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=THRESHOLD,
        model=build_judge(judge_model),
        strict_mode=False,
    )

    result = evaluate(
        test_cases=test_cases,
        metrics=[correctness],
        async_config=AsyncConfig(run_async=False),
        cache_config=CacheConfig(use_cache=False, write_cache=False),
        hyperparameters={
            "metric": "correctness",
            "collection": retriever.collection_name,
            "embedding_model": DEFAULT_EMBED_MODEL,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": retriever.top_k,
            "gen_model": gen_model,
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
    parser.add_argument("--gen-model", default="llama3.2:3b")
    parser.add_argument("--judge-model", default="qwen2.5:3b")
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()
    retriever = ChromaNomicRetriever(collection_name=args.collection, top_k=args.top_k)
    print_summary(
        "correctness",
        run(
            retriever,
            gen_model=args.gen_model,
            judge_model=args.judge_model,
            limit=args.limit,
            system_prompt=args.system_prompt,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        ),
    )


if __name__ == "__main__":
    main()
