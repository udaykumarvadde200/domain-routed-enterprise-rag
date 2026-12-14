"""Export all 5 DeepEval metric results side-by-side into one Excel-friendly audit CSV."""

import json
import pathlib
import pandas as pd

ROOT = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag")
EVAL_DIR = ROOT / "evaluation"
OUT_CSV = EVAL_DIR / "all_metrics_audit.csv"
METRICS = ("recall", "precision", "faithfulness", "correctness", "completeness")


def main() -> None:
    by_id: dict[str, dict] = {}
    order: list[str] = []

    for m in METRICS:
        path = EVAL_DIR / f"{m}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for r in data.get("rows", []):
            qid = str(r["id"])
            if qid not in by_id:
                order.append(qid)
                by_id[qid] = {
                    "id": qid,
                    "domain": r.get("domain", ""),
                    "question": r.get("question", ""),
                    "expected_answer": r.get("expected_answer", ""),
                    "generated_answer": "",
                    "retrieved_chunks": "",
                }
            rec = by_id[qid]
            if not rec["generated_answer"] and r.get("generated_answer") and "(generator not evaluated" not in str(r["generated_answer"]):
                rec["generated_answer"] = r["generated_answer"]
            if not rec["retrieved_chunks"] and r.get("retrieved_chunks"):
                rec["retrieved_chunks"] = "\n\n---\n\n".join(
                    f"[Chunk {i+1}]\n{c}" for i, c in enumerate(r["retrieved_chunks"])
                )
            rec[f"{m}_score"] = r.get("score")
            rec[f"{m}_passed"] = r.get("passed")
            rec[f"{m}_reason"] = r.get("reason", "")

    rows = [by_id[qid] for qid in order]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Exported {len(df)} test cases across {len(METRICS)} metrics to: {OUT_CSV}")


if __name__ == "__main__":
    main()
