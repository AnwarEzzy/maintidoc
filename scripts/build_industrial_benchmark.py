"""Build the bilingual industrial pilot from page-referenced DOE source notes."""

import argparse
import csv
import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import pymupdf

from scripts.stage2_dataset import Case


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "pumps-doe": ("train", "pumping system",
                  "https://www.energy.gov/sites/prod/files/2014/05/f16/pump.pdf"),
    "air-doe": ("train", "industrial compressed air",
                "https://www1.eere.energy.gov/manufacturing/tech_assistance/pdfs/compressed_air_sourcebook.pdf"),
    "pumps-trumbull": ("test", "Trumbull pumping station",
                       "https://www.energy.gov/sites/prod/files/2014/05/f16/case_study_sewage_pump.pdf"),
    "air-fuji": ("test", "Dayton compressed air",
                 "https://www.energy.gov/sites/default/files/2014/05/f16/fujifilm_case_study.pdf"),
}


def verify_pages(notes: list[dict], pdf_dir: Path) -> dict:
    sources = {}
    for name, (split, family, url) in SOURCES.items():
        path = pdf_dir / f"{name}.pdf"
        sources[name] = {"url": url, "split": split, "equipment_context": family,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        with pymupdf.open(path) as pdf:
            for note in (row for row in notes if row["document"] == name):
                page = int(note["page"])
                if not 1 <= page <= len(pdf):
                    raise ValueError(f"{note['id']}: page {page} outside {path.name}")
                text = " ".join(pdf[page - 1].get_text().casefold().split())
                if note["anchor"].casefold() not in text:
                    raise ValueError(f"{note['id']}: reference anchor missing on PDF page {page}")
    return sources


def build_cases(notes: list[dict]) -> tuple[list[Case], dict]:
    ids = [row["id"] for row in notes]
    if len(ids) != len(set(ids)) or {row["document"] for row in notes} != SOURCES.keys():
        raise ValueError("The source notes require unique IDs and all four source documents.")
    cases = []
    labels = {}
    for target in notes:
        split, context, _ = SOURCES[target["document"]]
        for language in ("fr", "en"):
            identifier = f"{target['id']}-{language}"
            candidates = [row for row in notes if SOURCES[row["document"]][0] == split]
            random.Random(identifier).shuffle(candidates)
            relevance = tuple(int(row["id"] == target["id"]) for row in candidates)
            cases.append(Case(
                identifier, split, language, target[f"question_{language}"], context,
                tuple(row["passage"] for row in candidates), relevance,
            ))
            labels[identifier] = [
                {"note": row["id"], "relevance": grade}
                for row, grade in zip(candidates, relevance, strict=True)
            ]
    return cases, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/corpus-metier"))
    args = parser.parse_args()

    with (ROOT / "eval/corpus-metier-notes.tsv").open(encoding="utf-8", newline="") as file:
        notes = list(csv.DictReader(file, delimiter="|"))
    cases, labels = build_cases(notes)
    sources = verify_pages(notes, args.pdf_dir)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "industrial-pilot.json").write_text(
        json.dumps([asdict(case) for case in cases], indent=2, ensure_ascii=False), encoding="utf-8",
    )
    (args.output / "industrial-provenance.json").write_text(
        json.dumps({
            "sources": sources,
            "notes": {n["id"]: {"document": n["document"], "pdf_page": int(n["page"])} for n in notes},
            "candidate_labels": labels,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    for split in ("train", "test"):
        subset = [case for case in cases if case.split == split]
        print(f"{split}: {len(subset)} questions, {sum(len(c.passages) for c in subset)} pairs")


if __name__ == "__main__":
    main()
