"""Unit tests for Phase 1 FinQA table-aware chunking using row finqa_6442."""

import json
import pathlib
import sys
import unittest

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.index_nomic_chunks import chunk_finqa_elements


class TestFinQAChunking(unittest.TestCase):
    def test_finqa_6442_chunks(self) -> None:
        df = pd.read_csv(ROOT / "data" / "subsets" / "ragbench_all_test.csv")
        row = df[df["id"] == "finqa_6442"].iloc[0]
        raw_docs = [str(r).strip() for r in json.loads(row["documents"]) if str(r).strip()]

        chunks = chunk_finqa_elements(raw_docs, chunk_size=1200, overlap=200)
        self.assertGreaterEqual(len(chunks), 1)

        first_text, first_type, first_years = chunks[0]
        self.assertEqual(first_type, "table")
        self.assertEqual(first_years, ["2016", "2017", "2018"])
        self.assertIn("shares in millions", first_text)
        self.assertIn("stock options ( 1 ) | 2018: 9 | 2017: 11 | 2016: 13", first_text)
        self.assertIn("convertible notes | 2018: 2014 | 2017: 14 | 2016: 14", first_text)

    def test_table_split_repeats_caption_and_header(self) -> None:
        raw_docs = [
            "consolidated debt schedule ( in millions ) .",
            json.dumps(
                [
                    ["instrument", "2018", "2017"],
                    ["senior notes due 2020", "100", "120"],
                    ["revolving credit facility", "200", "250"],
                    ["term loan due 2023", "300", "350"],
                    ["subordinated notes", "400", "450"],
                ]
            ),
        ]
        chunks = chunk_finqa_elements(raw_docs, chunk_size=170, overlap=30)
        self.assertGreater(len(chunks), 1)
        for text, ctype, years in chunks:
            self.assertEqual(ctype, "table")
            self.assertEqual(years, ["2017", "2018"])
            self.assertIn("consolidated debt schedule ( in millions )", text)
            self.assertIn("Columns: 2018 | 2017", text)


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data" / "subsets" / "ragbench_all_test.csv")
    row = df[df["id"] == "finqa_6442"].iloc[0]
    raw_docs = [str(r).strip() for r in json.loads(row["documents"]) if str(r).strip()]
    chunks = chunk_finqa_elements(raw_docs, chunk_size=1200, overlap=200)
    print(f"=== finqa_6442 chunks (count={len(chunks)}) ===")
    for idx, (text, ctype, years) in enumerate(chunks):
        print(f"--- Chunk {idx} | type={ctype} | years={years} | len={len(text)} ---")
        print(text)
    print()
    unittest.main()
