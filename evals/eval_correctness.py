"""Independent evaluation: Correctness (GEval, truth only — brevity is never penalized)."""

import argparse
import re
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


def _extract_numbers(text: str) -> list[float]:
    nums: list[float] = []
    for raw in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text):
        try:
            nums.append(float(raw.replace(",", "")))
        except ValueError:
            pass
    return nums


def _numbers_match(expected_text: str, actual_text: str, rel_tol: float = 0.015, abs_tol: float = 0.15) -> bool | None:
    """Check if the final key number(s) in expected_text appear in actual_text within tolerance."""
    exp_nums = _extract_numbers(expected_text)
    if not exp_nums:
        return None
    act_nums = _extract_numbers(actual_text)
    if not act_nums:
        return False
    # Check the final expected number (almost always the final computed answer in FinQA)
    target = exp_nums[-1]
    return any(abs(a - target) <= max(abs_tol, abs(target) * rel_tol) for a in act_nums)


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
        name="Correctness",
        evaluation_steps=[
            "Treat the expected output as the sole ground truth. NEVER use your own outside knowledge to decide if a claim is true.",
            "Compare only the factual claims in the actual output against the expected output.",
            "A claim is wrong only if it CONTRADICTS the expected output. Judge truth, not completeness.",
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
    summary = run_single_metric(
        "correctness",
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
    num_checks = [_numbers_match(tc.expected_output, tc.actual_output) for tc in test_cases]
    valid_num = [x for x in num_checks if x is not None]
    if valid_num:
        num_acc = round(sum(1 for x in valid_num if x) / len(valid_num), 4)
        print(f"-> deterministic numeric_accuracy: {num_acc} ({sum(valid_num)}/{len(valid_num)})", flush=True)
    return summary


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
