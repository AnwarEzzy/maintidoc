"""A frozen multilingual cross-encoder with an optional trained ranking head."""

import json
import os
import platform
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field


MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
FEATURES = ("cross_encoder", "retrieval_rank", "word_overlap", "identifier_match")
HEAD_PATH = Path(__file__).resolve().parents[1] / "models" / "stage2-reranker.json"
STOPWORDS = set("a an and are can ce ces comment de des du elle en est for how i in is it la le les me of on ou par pour que quel quelle qui the to un une what when which with you".split())
ID_PATTERN = re.compile(r"\b[a-z]{1,5}[- ]\d{1,5}\b", re.IGNORECASE)


class RankingHead(BaseModel):
    version: Literal[1] = 1
    backbone: str
    revision: str
    features: tuple[str, ...]
    weights: tuple[float, ...]
    dataset_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


@lru_cache(maxsize=1)
def load_encoder():
    from huggingface_hub import hf_hub_download
    from onnxruntime import InferenceSession, SessionOptions
    from tokenizers import Tokenizer

    arch = platform.machine().lower()
    filename = "model_quint8_avx2.onnx" if arch in {"x86_64", "amd64"} else "model.onnx"
    options = SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    path = hf_hub_download(MODEL_ID, f"onnx/{filename}", revision=REVISION)
    session = InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(hf_hub_download(MODEL_ID, "tokenizer.json", revision=REVISION))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    return tokenizer, session


def score_pairs(question: str, passages: list[str]) -> np.ndarray:
    if not passages:
        return np.empty(0, dtype=np.float64)
    tokenizer, session = load_encoder()
    scores = []
    for start in range(0, len(passages), 8):
        pairs = [(question, passage) for passage in passages[start:start + 8]]
        encodings = tokenizer.encode_batch(pairs)
        inputs = {
            "input_ids": [item.ids for item in encodings],
            "attention_mask": [item.attention_mask for item in encodings],
            "token_type_ids": [item.type_ids for item in encodings],
        }
        feed = {arg.name: np.asarray(inputs[arg.name], dtype=np.int64) for arg in session.get_inputs()}
        logits, *_ = session.run(None, feed)
        scores.extend(np.asarray(logits, dtype=np.float64).reshape(-1))
    if len(scores) != len(passages) or not np.isfinite(scores).all():
        raise RuntimeError("Le classement a produit des scores invalides.")
    return np.asarray(scores)


def matching_words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold())) - STOPWORDS


def passage_features(question: str, passages: list[str], scores: np.ndarray) -> np.ndarray:
    normalized = (scores - scores.mean()) / max(scores.std(), 0.25)
    words = matching_words(question)
    identifiers = {re.sub(r"[- ]", "", item.casefold()) for item in ID_PATTERN.findall(question)}
    features = []
    for rank, passage in enumerate(passages, 1):
        passage_ids = {re.sub(r"[- ]", "", item.casefold()) for item in ID_PATTERN.findall(passage)}
        features.append([
            float(normalized[rank - 1]),
            1.0 / rank,
            len(words & matching_words(passage)) / max(1, len(words)),
            len(identifiers & passage_ids) / max(1, len(identifiers)),
        ])
    return np.asarray(features, dtype=np.float64)


@lru_cache(maxsize=1)
def load_head() -> RankingHead:
    path = Path(os.getenv("MAINTIDOC_RERANKER_HEAD") or HEAD_PATH)
    head = RankingHead.model_validate_json(path.read_text(encoding="utf-8"))
    if (head.backbone, head.revision, head.features) != (MODEL_ID, REVISION, FEATURES):
        raise ValueError("Le modèle de classement et son adaptateur ne correspondent pas.")
    if len(head.weights) != len(FEATURES) or not np.isfinite(head.weights).all():
        raise ValueError("Les poids du classement adapté sont invalides.")
    return head


def order(scores: np.ndarray) -> list[int]:
    return np.argsort(-scores, kind="stable").tolist()


def rank_passages(question: str, passages: list[str], mode: str) -> list[int]:
    if mode not in {"none", "base", "adapted"}:
        raise ValueError(f"Mode de classement inconnu : {mode}")
    indices = list(range(len(passages)))
    if mode == "none" or len(passages) < 2:
        return indices
    scores = score_pairs(question, passages)
    if mode == "base":
        return order(scores)
    features = passage_features(question, passages, scores)
    return order(features @ np.asarray(load_head().weights))
