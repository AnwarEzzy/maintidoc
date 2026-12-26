"""Create reranking cases from the double-reviewed subset of TechManualQA-700."""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from scripts.stage2_dataset import Case


ARCHIVE_MD5 = "cbd7984bd8506777d3d805c7acff4e4f"
SOURCE = "https://doi.org/10.5281/zenodo.17410809"
TEST_MANUALS = {"bosch_oven.pdf", "ford_mach_e.pdf", "makita_drill.pdf", "prusa_3d-printer.pdf"}


def reviewed(row: dict) -> bool:
    return (
        isinstance(row["gt_answer_snippet"], str)
        and bool(row["gt_answer_snippet"].strip())
        and str(row["gt_page_number"]).isdigit()
        and (all(row[f"annotator_{name}_correctness"] == "Correct"
                 and row[f"annotator_{name}_groundedness"] == "Fully Grounded" for name in ("A", "B"))
             or all(row[f"annotator_{name}_snippet_correctness"] == "Correct" for name in ("A", "B")))
    )


def make_cases(rows: list[dict], *, same_manual: bool = False) -> tuple[list[Case], dict]:
    grouped = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["question_id"]):
        if reviewed(row):
            grouped["test" if row["doc_id"] in TEST_MANUALS else "train"].append(row)

    def raw_snippet(row):
        return " ".join(row["gt_answer_snippet"].split())

    cases, provenance = [], {}
    for split, records in sorted(grouped.items()):
        for positive in records[:160] if split == "train" else records:
            identifier = positive["question_id"]
            rng = random.Random(identifier)
            other_manuals = [row for row in records if row["doc_id"] != positive["doc_id"]]
            rng.shuffle(other_manuals)
            similar_candidates = []
            if same_manual:
                similar_candidates = [
                    row for row in records
                    if row["doc_id"] == positive["doc_id"]
                    and int(row["gt_page_number"]) != int(positive["gt_page_number"])
                ]
                rng.shuffle(similar_candidates)
            candidates = [positive]
            used_text = {raw_snippet(positive).casefold()}
            for candidate in similar_candidates[:4] + other_manuals:
                answer = raw_snippet(candidate).casefold()
                if answer not in used_text:
                    candidates.append(candidate)
                    used_text.add(answer)
                if len(candidates) == 9:
                    break
            if len(candidates) != 9:
                raise ValueError(f"{identifier}: not enough reviewed candidates from other manuals")
            rng.shuffle(candidates)
            doc_name = positive["doc_id"].removesuffix(".pdf").replace("_", " ")
            cases.append(Case(
                identifier, split, "en", f"For the {doc_name}: {positive['question_text']}",
                f"Manual: {doc_name}",
                tuple(f"{row['doc_id']}: {raw_snippet(row)}" for row in candidates),
                tuple(int(row is positive) for row in candidates),
            ))
            provenance[identifier] = [{
                "manual": row["doc_id"], "page": int(row["gt_page_number"]),
                "source_question": row["question_id"], "relevance": int(row is positive),
            } for row in candidates]

    count = sum(len(case.passages) for case in cases if case.split == "train")
    if not 800 <= count <= 1500 or not any(case.split == "test" for case in cases):
        raise ValueError(f"Unexpected corpus size: {count} training pairs")
    return cases, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/techmanualqa"))
    parser.add_argument("--same-manual", action="store_true",
                        help="Include up to four candidate negatives from other pages of the same manual.")
    options = parser.parse_args()
    if hashlib.md5(options.archive.read_bytes(), usedforsecurity=False).hexdigest() != ARCHIVE_MD5:
        parser.error("The archive does not match the published TechManualQA-700 record.")
    with ZipFile(options.archive) as archive:
        content = archive.read("TechManualQA_700/TechManualQA_700.jsonl")
    cases, provenance = make_cases(
        [json.loads(line) for line in content.splitlines()], same_manual=options.same_manual,
    )
    options.output.mkdir(parents=True, exist_ok=True)
    (options.output / "techmanualqa.json").write_text(
        json.dumps([asdict(case) for case in cases], ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (options.output / "provenance.json").write_text(
        json.dumps({
            "source": SOURCE, "license": "CC-BY-4.0",
            "same_manual_candidates": options.same_manual, "cases": provenance,
        }, indent=2), encoding="utf-8",
    )
    for split in ("train", "test"):
        selected = [case for case in cases if case.split == split]
        print(f"{split}: {len(selected)} questions, {sum(len(case.passages) for case in selected)} pairs")


if __name__ == "__main__":
    main()
