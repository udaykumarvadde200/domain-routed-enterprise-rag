"""Print before/after table of all 5 metrics vs baseline_snapshot and export failed_cases.csv."""

import json
import pathlib
import pandas as pd

ROOT = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag")
EVAL_DIR = ROOT / "evaluation"
BASE_DIR = EVAL_DIR / "baseline_snapshot"
OUT_CSV = EVAL_DIR / "failed_cases.csv"
METRICS = ("recall", "precision", "faithfulness", "correctness", "completeness")


def main() -> None:
    print("\n=== Before / After Comparison (all 5 metrics) ===")
    print(f"{'Metric':<15} | {'Before':>8} | {'After':>8} | {'Delta':>8} | {'Pass Rate':>9}")
    print("-" * 60)

    by_id: dict[str, dict] = {}
    order: list[str] = []

    for m in METRICS:
        b_path = BASE_DIR / f"{m}.json"
        a_path = EVAL_DIR / f"{m}.json"
        b_avg = json.loads(b_path.read_text(encoding="utf-8"))["avg_score"] if b_path.exists() else None
        a_data = json.loads(a_path.read_text(encoding="utf-8")) if a_path.exists() else {}
        a_avg = a_data.get("avg_score")
        a_pass = a_data.get("pass_rate")
        delta = (a_avg - b_avg) if (a_avg is not None and b_avg is not None) else None
        b_str = f"{b_avg:.4f}" if b_avg is not None else "-"
        a_str = f"{a_avg:.4f}" if a_avg is not None else "-"
        d_str = f"{delta:+.4f}" if delta is not None else "-"
        p_str = f"{a_pass*100:.1f}%" if a_pass is not None else "-"
        print(f"{m:<15} | {b_str:>8} | {a_str:>8} | {d_str:>8} | {p_str:>9}")

        for r in a_data.get("rows", []):
            qid = str(r["id"])
            if qid not in by_id:
                order.append(qid)
                by_id[qid] = {
                    "id": qid,
                    "domain": r.get("domain", ""),
                    "question": r.get("question", ""),
                    "expected_answer": r.get("expected_answer", ""),
                    "generated_answer": "",
                    "chunks": "",
                }
            rec = by_id[qid]
            if not rec["generated_answer"] and r.get("generated_answer") and "(generator not evaluated" not in str(r["generated_answer"]):
                rec["generated_answer"] = r["generated_answer"]
            if not rec["chunks"] and r.get("retrieved_chunks"):
                rec["chunks"] = "\n\n---\n\n".join(
                    f"[Passage {i+1}]\n{c}" for i, c in enumerate(r["retrieved_chunks"])
                )
            rec[f"{m}_score"] = r.get("score")
            rec[f"{m}_passed"] = r.get("passed")
            rec[f"{m}_reason"] = r.get("reason", "")

    failed_rows = []
    for qid in order:
        rec = by_id[qid]
        if any(rec.get(f"{m}_passed") is False for m in METRICS):
            failed_rows.append(rec)

    pd.DataFrame(failed_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(failed_rows)} cases failing >=1 metric to: {OUT_CSV}")


if __name__ == "__main__":
    main()
