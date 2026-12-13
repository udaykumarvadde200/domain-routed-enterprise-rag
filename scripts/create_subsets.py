import json
import pathlib
import re
import numpy as np
import pandas as pd

SEED = 42
TRAIN_N = 35 
TEST_N = 15

DATA_DIR = pathlib.Path(r"c:\Users\uday2\Downloads\enterprise-rag\data")
OUT_DIR = DATA_DIR / "subsets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_json_safe(value):
    if pd.isna(value):
        return None
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return None


def doc_indices_from_keys(keys) -> set[int]:
    indices: set[int] = set()
    if not isinstance(keys, list):
        return indices
    for k in keys:
        m = re.match(r"^(\d+)", str(k).strip())
        if m:
            indices.add(int(m.group(1)))
    return indices


def rag_complexity(keys) -> str:
    n_keys = len(keys) if isinstance(keys, list) else 0
    n_docs = len(doc_indices_from_keys(keys))
    if n_keys >= 4 or n_docs >= 2:
        return "complex"
    if n_keys >= 2: 
        return "medium"
    return "simple"


def sql_complexity(query: str) -> str:
    q = str(query).upper()
    if any(kw in q for kw in (" JOIN ", " UNION ", " INTERSECT ", " EXCEPT ")) or q.count("SELECT ") >= 2:
        return "complex"
    if any(kw in q for kw in ("GROUP BY", "ORDER BY", "HAVING", "COUNT(", "SUM(", "AVG(", "MAX(", "MIN(")):
        return "medium"
    return "simple"


def assign_length_buckets(series: pd.Series) -> pd.Series:
    word_counts = series.fillna("").astype(str).str.split().str.len()
    q1 = word_counts.quantile(1 / 3)
    q2 = word_counts.quantile(2 / 3)

    def bucket(wc: int) -> str:
        if wc <= q1:
            return "short"
        if wc <= q2:
            return "medium"
        return "long"

    return word_counts.map(bucket)


def stratified_sample(df: pd.DataFrame, n: int, seed: int = SEED) -> pd.DataFrame:
    """Select n rows as evenly as possible across (length_bucket, complexity_bucket) strata."""
    rng = np.random.default_rng(seed)
    strata_keys = sorted(df.groupby(["length_bucket", "complexity_bucket"]).groups.keys())
    groups = {
        k: df.loc[df.groupby(["length_bucket", "complexity_bucket"]).groups[k]]
        .sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
        .index.tolist()
        for k in strata_keys
    }

    selected_idx: list[int] = []
    # Round-robin across strata until we hit n (guarantees max diversity across all types)
    while len(selected_idx) < n:
        added_this_round = False
        for k in strata_keys:
            if groups[k]:
                selected_idx.append(groups[k].pop(0))
                added_this_round = True
                if len(selected_idx) == n:
                    break
        if not added_this_round:
            break

    return df.loc[selected_idx].copy().reset_index(drop=True)


def print_coverage(name: str, split: str, df: pd.DataFrame) -> None:
    len_counts = df["length_bucket"].value_counts().to_dict()
    cmp_counts = df["complexity_bucket"].value_counts().to_dict()
    print(
        f"  {name:<8} {split:<5} (n={len(df):2d}) | "
        f"length: short={len_counts.get('short',0)}, med={len_counts.get('medium',0)}, long={len_counts.get('long',0)} | "
        f"complexity: simple={cmp_counts.get('simple',0)}, med={cmp_counts.get('medium',0)}, complex={cmp_counts.get('complex',0)}"
    )


def build_ragbench_subset(domain: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_raw = pd.read_csv(DATA_DIR / "ragbench" / domain / "train-00000-of-00001.csv")
    test_raw = pd.read_csv(DATA_DIR / "ragbench" / domain / "test-00000-of-00001.csv")

    def prepare(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["_keys"] = df["all_relevant_sentence_keys"].map(parse_json_safe)
        df["_docs"] = df["documents"].map(parse_json_safe)
        valid = (
            df["question"].fillna("").astype(str).str.strip().ne("")
            & df["response"].fillna("").astype(str).str.strip().ne("")
            & df["_docs"].map(lambda x: isinstance(x, list) and len(x) > 0)
            & df["_keys"].map(lambda x: isinstance(x, list) and len(x) > 0)
        )
        df = df.loc[valid].copy()
        df["domain"] = domain
        df["question_word_count"] = df["question"].astype(str).str.split().str.len()
        df["length_bucket"] = assign_length_buckets(df["question"])
        df["complexity_bucket"] = df["_keys"].map(rag_complexity)
        return df.drop(columns=["_keys", "_docs"])

    train_valid = prepare(train_raw)
    test_valid = prepare(test_raw)

    # Ensure zero question overlap between train and test pools
    train_questions = set(train_valid["question"].str.strip().str.lower())
    test_valid = test_valid.loc[~test_valid["question"].str.strip().str.lower().isin(train_questions)]

    train_sub = stratified_sample(train_valid, TRAIN_N, seed=SEED)
    test_sub = stratified_sample(test_valid, TEST_N, seed=SEED + 1)

    train_sub.to_csv(OUT_DIR / f"{domain}_train.csv", index=False, encoding="utf-8-sig")
    test_sub.to_csv(OUT_DIR / f"{domain}_test.csv", index=False, encoding="utf-8-sig")

    print_coverage(domain, "train", train_sub)
    print_coverage(domain, "test", test_sub)
    return train_sub, test_sub


def build_spider_subset() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_raw = pd.read_csv(DATA_DIR / "spider" / "spider" / "train-00000-of-00001.csv")
    val_raw = pd.read_csv(DATA_DIR / "spider" / "spider" / "validation-00000-of-00001.csv")

    def prepare(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        valid = (
            df["question"].fillna("").astype(str).str.strip().ne("")
            & df["query"].fillna("").astype(str).str.strip().ne("")
            & df["db_id"].fillna("").astype(str).str.strip().ne("")
        )
        df = df.loc[valid].copy()
        df["domain"] = "spider"
        df["question_word_count"] = df["question"].astype(str).str.split().str.len()
        df["length_bucket"] = assign_length_buckets(df["question"])
        df["complexity_bucket"] = df["query"].map(sql_complexity)
        return df

    train_valid = prepare(train_raw)
    test_valid = prepare(val_raw)

    train_questions = set(train_valid["question"].str.strip().str.lower())
    test_valid = test_valid.loc[~test_valid["question"].str.strip().str.lower().isin(train_questions)]

    train_sub = stratified_sample(train_valid, TRAIN_N, seed=SEED)
    test_sub = stratified_sample(test_valid, TEST_N, seed=SEED + 1)

    train_sub.to_csv(OUT_DIR / "spider_train.csv", index=False, encoding="utf-8-sig")
    test_sub.to_csv(OUT_DIR / "spider_test.csv", index=False, encoding="utf-8-sig")

    print_coverage("spider", "train", train_sub)
    print_coverage("spider", "test", test_sub)
    return train_sub, test_sub


def main() -> None:
    print(f"Creating stratified subsets (seed={SEED}: {TRAIN_N} train / {TEST_N} test per domain)...")
    all_rag_train, all_rag_test = [], []
    for domain in ("covidqa", "techqa", "finqa"):
        tr, te = build_ragbench_subset(domain)
        all_rag_train.append(tr)
        all_rag_test.append(te)

    build_spider_subset()

    # Combined RAGBench splits for convenience (routing & overall eval)
    pd.concat(all_rag_train, ignore_index=True).to_csv(
        OUT_DIR / "ragbench_all_train.csv", index=False, encoding="utf-8-sig"
    )
    pd.concat(all_rag_test, ignore_index=True).to_csv(
        OUT_DIR / "ragbench_all_test.csv", index=False, encoding="utf-8-sig"
    )
    print(f"\nSaved all subset CSVs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
