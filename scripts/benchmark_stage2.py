"""Train the ranking head and score untouched equipment and question templates."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from scripts.reranker import FEATURES, HEAD_PATH, MODEL_ID, REVISION, RankingHead, order, passage_features, score_pairs
from scripts.search_chunks import embed_query
from scripts.stage2_dataset import DATASET_VERSION, Case, synthetic_cases


def fingerprint(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def dcg(relevance: list[int], limit: int) -> float:
    return sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(relevance[:limit]))


def metrics(relevance: list[int], ranked: list[int]) -> tuple[float, float]:
    ranked_relevance = [relevance[index] for index in ranked]
    ideal = dcg(sorted(relevance, reverse=True), 5)
    ndcg = dcg(ranked_relevance, 5) / ideal if ideal else 0.0
    mrr = next((1 / rank for rank, grade in enumerate(ranked_relevance[:10], 1) if grade > 0), 0.0)
    return ndcg, mrr


def rank_examples(cases: list[Case], cache_dir: Path) -> list[dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    feature_cache = cache_dir / "scored-cases.json"
    cache_key = fingerprint([MODEL_ID, REVISION, FEATURES, DATASET_VERSION, [asdict(c) for c in cases]])
    if feature_cache.is_file():
        saved = json.loads(feature_cache.read_text(encoding="utf-8"))
        if saved.get("key") == cache_key:
            return saved["rows"]

    cached_embeddings = {}

    def vector(text):
        if text not in cached_embeddings:
            cached_embeddings[text] = np.asarray(embed_query(text), dtype=np.float32)
        return cached_embeddings[text]

    rows = []
    for number, case in enumerate(cases, 1):
        enriched = f"{case.question}\nIndices visibles : {case.observation}"
        embeddings = np.stack([vector(passage) for passage in case.passages])
        question_order = order(embeddings @ vector(case.question))
        enriched_order = order(embeddings @ vector(enriched))
        fused = np.zeros(len(case.passages))
        for ranking in (question_order, enriched_order):
            for rank, index in enumerate(ranking, 1):
                fused[index] += 1 / (10 + rank)
        baseline = order(fused)
        passages = [case.passages[index] for index in baseline]
        scores = score_pairs(enriched, passages)
        rows.append({
            "id": case.identifier, "split": case.split, "language": case.language,
            "relevance": [case.relevance[index] for index in baseline],
            "scores": scores.tolist(), "features": passage_features(enriched, passages, scores).tolist(),
        })
        if number % 20 == 0 or number == len(cases):
            print(f"Scored {number}/{len(cases)} questions", flush=True)
    feature_cache.write_text(json.dumps({"key": cache_key, "rows": rows}), encoding="utf-8")
    return rows


def train_head(rows: list[dict]) -> np.ndarray:
    differences = []
    for row in rows:
        features = np.asarray(row["features"], dtype=np.float64)
        labels = row["relevance"]
        for positive, grade in enumerate(labels):
            for negative, other_grade in enumerate(labels):
                if grade > other_grade:
                    differences.append(features[positive] - features[negative])
    if not differences:
        raise ValueError("The ranking head needs both relevant and irrelevant examples.")
    pairs = np.stack(differences)
    prior = np.asarray([1.0, 0.0, 0.0, 0.0])
    weights = prior.copy()
    for _ in range(450):
        probability = np.exp(-np.logaddexp(0, pairs @ weights))
        gradient = -(pairs.T @ probability) / len(pairs) + 0.025 * (weights - prior)
        weights -= 0.15 * gradient
    return weights


def validate_cases(cases: list[Case]) -> None:
    if {case.split for case in cases} != {"train", "test"}:
        raise ValueError("Supply both train and test cases.")
    if len({case.identifier for case in cases}) != len(cases):
        raise ValueError("Case identifiers must be unique.")
    by_split = {"train": set(), "test": set()}
    for case in cases:
        if (len(case.passages) != len(case.relevance) or len(case.passages) < 2
                or min(case.relevance) != 0 or not any(case.relevance)):
            raise ValueError(f"{case.identifier}: each passage requires a grade and both classes must be present.")
        by_split[case.split].update(text.strip().casefold() for text in (case.question, *case.passages))
    if by_split["train"] & by_split["test"]:
        raise ValueError("Training and test splits must not share questions or passages.")


def evaluate(rows: list[dict], weights: np.ndarray) -> dict:
    values = {"none": [], "base": [], "adapted": []}
    for row in rows:
        labels = row["relevance"]
        values["none"].append(metrics(labels, list(range(len(labels)))))
        values["base"].append(metrics(labels, order(np.asarray(row["scores"]))))
        values["adapted"].append(metrics(labels, order(np.asarray(row["features"]) @ weights)))
    return {
        mode: {"nDCG@5": float(np.mean(value, axis=0)[0]), "MRR@10": float(np.mean(value, axis=0)[1])}
        for mode, value in values.items()
    }


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the Stage 2 ranking head.")
    parser.add_argument("--output", type=Path, default=Path("data/processed/stage2"))
    parser.add_argument("--head", type=Path, default=HEAD_PATH)
    parser.add_argument("--dataset", type=Path, help="Use an annotated dataset with the exported JSON schema.")
    args = parser.parse_args()

    started = time.monotonic()
    cases = (TypeAdapter(list[Case]).validate_json(args.dataset.read_text(encoding="utf-8"))
             if args.dataset else synthetic_cases())
    validate_cases(cases)
    dataset = [asdict(case) for case in cases]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dataset.json").write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = rank_examples(cases, args.output)
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    weights = train_head(train)
    head = RankingHead(backbone=MODEL_ID, revision=REVISION, features=FEATURES,
                       weights=tuple(weights.tolist()), dataset_sha256=fingerprint(dataset))
    args.head.parent.mkdir(parents=True, exist_ok=True)
    args.head.write_text(head.model_dump_json(indent=2) + "\n", encoding="utf-8")
    report = {
        "dataset": args.dataset.name if args.dataset else DATASET_VERSION,
        "dataset_sha256": head.dataset_sha256,
        "train_questions": len(train), "train_labeled_pairs": sum(len(r["relevance"]) for r in train),
        "test_questions": len(test), "test_labeled_pairs": sum(len(r["relevance"]) for r in test),
        "metrics": evaluate(test, weights),
        "by_language": {lang: evaluate([row for row in test if row["language"] == lang], weights)
                        for lang in sorted({row["language"] for row in test})},
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
