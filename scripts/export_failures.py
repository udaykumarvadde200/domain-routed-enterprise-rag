"""Export failed correctness examples to an Excel-friendly CSV with full audit fields."""

import json
import pathlib
import re
import pandas as pd

from evals.harness import (
    DEFAULT_COLLECTION,
    DEFAULT_TEST_CSV,
    DEFAULT_TOP_K,
    ChromaNomicRetriever,
    generate_answer,
)

ROOT = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag")
CORRECTNESS_JSON = ROOT / "evaluation" / "correctness.json"
OUT_CSV = ROOT / "evaluation" / "failed_correctness_audit.csv"


def extract_finqa_details(row: pd.Series) -> tuple[str, str]:
    """Extract gold numerical evidence sentences and calculation steps for FinQA rows."""
    if str(row["domain"]) != "finqa":
        return "", ""

    # Map sentence key (e.g., "2b") -> sentence text from documents_sentences
    evidence_lines: list[str] = []
    try:
        rel_keys = set(json.loads(row["all_relevant_sentence_keys"]))
        docs_sents = json.loads(row["documents_sentences"])
        for doc_sents in docs_sents:
            for item in doc_sents:
                if isinstance(item, list) and len(item) >= 2 and item[0] in rel_keys:
                    evidence_lines.append(f"[{item[0]}] {item[1]}")
    except Exception:
        pass

    # Extract calculation / math lines from expected response
    calc_lines: list[str] = []
    for line in str(row["response"]).splitlines():
        s = line.strip()
        if any(op in s for op in ("=", "/", "*", "+", "-", "%", "divide", "multiply", "subtract", "add")):
            if re.search(r"\d", s):
                calc_lines.append(s)

    return "\n".join(evidence_lines), "\n".join(calc_lines)


def main() -> None:
    report = json.loads(CORRECTNESS_JSON.read_text(encoding="utf-8"))
    meta = report.get("metadata", {})
    collection_name = meta.get("collection", DEFAULT_COLLECTION)
    top_k = int(meta.get("top_k", DEFAULT_TOP_K))
    gen_model = meta.get("gen_model", "llama3.2:3b")

    df = pd.read_csv(DEFAULT_TEST_CSV).set_index("id")
    fails = [r for r in report["rows"] if r["score"] is not None and r["score"] < 0.7]
    print(f"Exporting {len(fails)} failed examples (collection={collection_name}, gen_model={gen_model})...")

    retriever = ChromaNomicRetriever(collection_name=collection_name, top_k=top_k)
    audit_rows: list[dict] = []

    for i, r in enumerate(fails, start=1):
        qid = r["id"]
        src_row = df.loc[qid]
        question = str(src_row["question"])
        expected = str(src_row["response"])

        chunks, doc_ids = retriever.invoke_with_ids(question)
        generated = r.get("generated_answer") or generate_answer(gen_model, question, chunks)
        num_evidence, calc_steps = extract_finqa_details(src_row)

        audit_rows.append(
            {
                "id": qid,
                "domain": r["domain"],
                "question": question,
                "expected_answer": expected,
                "generated_answer": generated,
                "retrieved_chunks": "\n\n---\n\n".join(
                    f"[Chunk {idx+1} | doc_id={did[:12]}]\n{txt}"
                    for idx, (txt, did) in enumerate(zip(chunks, doc_ids))
                ),
                "retrieved_document_ids": json.dumps(doc_ids),
                "correctness_score": r["score"],
                "judge_reason": r.get("reason", ""),
                "finqa_numerical_evidence": num_evidence,
                "finqa_calculation_steps": calc_steps,
            }
        )
        print(f"  [{i}/{len(fails)}] {r['domain']} {qid} (score={r['score']})")

    pd.DataFrame(audit_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved audit CSV to: {OUT_CSV}")


if __name__ == "__main__":
    main()
