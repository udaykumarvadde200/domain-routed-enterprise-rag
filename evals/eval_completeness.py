"""Independent evaluation: Completeness (GEval, coverage only — correctness judged separately)."""

import argparse
import time
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from dotenv import load_dotenv

from evals.harness import (
    DEFAULT_COLLECTION,
    DEFAULT_TEST_CSV,
    DEFAULT_TOP_K,
    EVAL_DIR,
    FINQA_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_judge,
    load_goldens,
    run_single_metric,
)
from src.pipeline import EnterpriseRAGPipeline

load_dotenv()
THRESHOLD = 0.7


def run(
    pipeline: EnterpriseRAGPipeline,
    judge_model: str = "qwen2.5:7b",
    limit: int | None = None,
    per_domain: int | None = None,
    domain: str | None = None,
    split: str = "test",
    out_dir: str = str(EVAL_DIR),
) -> dict:
    goldens = load_goldens(DEFAULT_TEST_CSV, limit=limit, per_domain=per_domain, domain=domain, split=split)
    test_cases = []
    for idx, g in enumerate(goldens, start=1):
        t0 = time.perf_counter()
        res = pipeline.ask(g["query"])
        print(f"  [gen {idx}/{len(goldens)}] {g['id']} ({time.perf_counter() - t0:.1f}s, retried={res.retried})", flush=True)
        g["retrieved_doc_ids"] = res.doc_ids
        test_cases.append(
            LLMTestCase(
                input=g["query"],
                expected_output=g["ideal_answer"],
                retrieval_context=res.contexts,
                actual_output=res.answer,
            )
        )
    metric = GEval(
        name="Completeness",
        evaluation_steps=[
            "Identify the key points contained in the expected output.",
            "Check how many of those key points are addressed in the actual output.",
            "Penalize the actual output for each key point from the expected output that it omits or only partially covers.",
            "Judge coverage only. Do NOT lower the score because a covered point is stated incorrectly --- factual correctness is judged separately.",
            "Do NOT penalize the actual output for adding extra information beyond the expected output.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Addresses essentially all key points in the expected output."),
            Rubric(score_range=(5, 8), expected_outcome="Covers the main key points but misses one or more."),
            Rubric(score_range=(0, 4), expected_outcome="Misses several key points; only partially covers the expected output."),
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
    return run_single_metric(
        "completeness",
        metric,
        test_cases,
        goldens,
        threshold=THRESHOLD,
        out_dir=out_dir,
        metadata={
            "collection": pipeline.retriever.collection_name,
            "top_k": pipeline.retriever.top_k,
            "rerank": pipeline.retriever.rerank,
            "rerank_model": pipeline.retriever.rerank_model if pipeline.retriever.rerank else None,
            "gen_model": pipeline.gen_model,
            "judge_model": judge_model,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--gen-model", default="qwen2.5:7b")
    parser.add_argument("--judge-model", default="qwen2.5:7b")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--per-domain", type=int, default=None)
    parser.add_argument("--domain", default=None)
    parser.add_argument("--source-filter", default=None)
    parser.add_argument("--fetch-k", type=int, default=15)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--out-dir", default=str(EVAL_DIR))
    args = parser.parse_args()
    pipeline = EnterpriseRAGPipeline(
        collection_name=args.collection,
        top_k=args.top_k,
        gen_model=args.gen_model,
        source_filter=args.source_filter,
        fetch_k=args.fetch_k,
        hybrid=args.hybrid,
        enable_retry=not args.no_retry,
        system_prompt=FINQA_SYSTEM_PROMPT if (args.domain == "finqa" or args.source_filter == "finqa") else SYSTEM_PROMPT,
    )
    run(pipeline, judge_model=args.judge_model, limit=args.limit, per_domain=args.per_domain, domain=args.domain, split=args.split, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
