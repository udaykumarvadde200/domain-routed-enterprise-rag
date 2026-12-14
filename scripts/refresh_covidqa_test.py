"""Replace covidqa_test.csv with 15 completely unseen covidqa test rows (zero leakage)."""

import json
import pathlib
import re
import numpy as np
import pandas as pd

SEED = 99
TEST_N = 15
DATA_DIR = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag\data")
SUBSETS_DIR = DATA_DIR / "subsets"


def parse_json_safe(val):
    if pd.isna(val):
        return None
    try:
        return json.loads(val)
    except Exception:
        return None


def doc_indices_from_keys(keys) -> set[int]:
    out = set()
    if isinstance(keys, list):
        for k in keys:
            if m := re.match(r"^(\d+)", str(k).strip()):
                out.add(int(m.group(1)))
    return out


def rag_complexity(keys) -> str:
    n_keys = len(keys) if isinstance(keys, list) else 0
    n_docs = len(doc_indices_from_keys(keys))
    if n_keys >= 4 or n_docs >= 2:
        return "complex"
    if n_keys >= 2:
        return "medium"
    return "simple"


def assign_length_buckets(series: pd.Series) -> pd.Series:
    wc = series.fillna("").astype(str).str.split().str.len()
    q1, q2 = wc.quantile(1 / 3), wc.quantile(2 / 3)
    return wc.map(lambda w: "short" if w <= q1 else ("medium" if w <= q2 else "long"))


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    strata_keys = sorted(df.groupby(["length_bucket", "complexity_bucket"]).groups.keys())
    groups = {
        k: df.loc[df.groupby(["length_bucket", "complexity_bucket"]).groups[k]]
        .sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
        .index.tolist()
        for k in strata_keys
    }
    selected = []
    while len(selected) < n:
        progressed = False
        for k in strata_keys:
            if groups[k]:
                selected.append(groups[k].pop(0))
                progressed = True
                if len(selected) == n:
                    break
        if not progressed:
            break
    return df.loc[selected].copy().reset_index(drop=True)


def main() -> None:
    old_test = pd.read_csv(SUBSETS_DIR / "covidqa_test.csv")
    old_train = pd.read_csv(SUBSETS_DIR / "covidqa_train.csv")

    used_ids = set(old_test["id"].astype(str)) | set(old_train["id"].astype(str))
    used_qs = set(old_test["question"].astype(str).str.strip().str.lower()) | set(
        old_train["question"].astype(str).str.strip().str.lower()
    )

    raw = pd.read_csv(DATA_DIR / "ragbench" / "covidqa" / "test-00000-of-00001.csv")
    raw["_keys"] = raw["all_relevant_sentence_keys"].map(parse_json_safe)
    raw["_docs"] = raw["documents"].map(parse_json_safe)

    valid = (
        ~raw["id"].astype(str).isin(used_ids)
        & ~raw["question"].astype(str).str.strip().str.lower().isin(used_qs)
        & raw["question"].fillna("").astype(str).str.strip().ne("")
        & raw["response"].fillna("").astype(str).str.strip().ne("")
        & raw["_docs"].map(lambda x: isinstance(x, list) and len(x) > 0)
        & raw["_keys"].map(lambda x: isinstance(x, list) and len(x) > 0)
    )
    pool = raw.loc[valid].copy()
    pool["domain"] = "covidqa"
    pool["question_word_count"] = pool["question"].astype(str).str.split().str.len()
    pool["length_bucket"] = assign_length_buckets(pool["question"])
    pool["complexity_bucket"] = pool["_keys"].map(rag_complexity)
    pool = pool.drop(columns=["_keys", "_docs"])

    new_test = stratified_sample(pool, TEST_N, seed=SEED)
    overlap = set(new_test["id"].astype(str)) & used_ids
    assert len(overlap) == 0, f"Overlap detected: {overlap}"

    new_test.to_csv(SUBSETS_DIR / "covidqa_test.csv", index=False, encoding="utf-8-sig")

    # Rebuild ragbench_all_test.csv cleanly
    all_test = pd.concat(
        [
            new_test,
            pd.read_csv(SUBSETS_DIR / "techqa_test.csv"),
            pd.read_csv(SUBSETS_DIR / "finqa_test.csv"),
        ],
        ignore_index=True,
    )
    all_test.to_csv(SUBSETS_DIR / "ragbench_all_test.csv", index=False, encoding="utf-8-sig")

    lc = new_test["length_bucket"].value_counts().to_dict()
    cc = new_test["complexity_bucket"].value_counts().to_dict()
    print(f"Replaced covidqa_test.csv with {len(new_test)} brand-new unseen rows (0 overlap with prior test/train).")
    print(f"  length: short={lc.get('short',0)}, med={lc.get('medium',0)}, long={lc.get('long',0)}")
    print(f"  complexity: simple={cc.get('simple',0)}, med={cc.get('medium',0)}, complex={cc.get('complex',0)}")
    print(f"Rebuilt ragbench_all_test.csv ({len(all_test)} rows total).")


if __name__ == "__main__":
    main()
