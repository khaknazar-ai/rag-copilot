"""Measure source selection and refusals on eval/questions.jsonl.

Run after indexing data/sample. Only retrieval is measured, not answer wording.
"""

import argparse
import json
from pathlib import Path

from app.retrieval.retriever import Retriever


QUESTIONS_PATH = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"


def load_questions(split: str) -> list[dict]:
    with QUESTIONS_PATH.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    return [row for row in rows if split in ("all", row["split"])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    retriever = Retriever()
    answerable = refused = right_source = right_refusal = 0

    for row in load_questions(args.split):
        chunks = retriever.retrieve(row["question"])
        top = chunks[0]["filename"] if chunks else None
        ok = top == row["expected"]

        if row["expected"]:
            answerable += 1
            right_source += ok
        else:
            refused += 1
            right_refusal += ok

        if args.verbose and not ok:
            print(f"MISS expected={row['expected']} got={top} | {row['question']}")

    print(f"split={args.split}")
    print(f"correct source first: {right_source}/{answerable}")
    print(f"unrelated questions refused: {right_refusal}/{refused}")


if __name__ == "__main__":
    main()
