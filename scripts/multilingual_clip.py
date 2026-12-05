"""Rank an image shortlist with multilingual text in the OpenAI CLIP space."""

import os
import platform
from functools import lru_cache
from pathlib import Path

import numpy as np


TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
TEXT_REVISION = "58edf8cada9e398793dca955574a48cbb7f18be2"


def unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if vector.shape != (512,) or not np.isfinite(norm) or norm <= 0:
        raise RuntimeError("CLIP a produit un vecteur invalide.")
    return vector / norm


@lru_cache(maxsize=1)
def load_text_encoder():
    from huggingface_hub import hf_hub_download
    from onnxruntime import InferenceSession, SessionOptions
    from safetensors.numpy import load_file
    from tokenizers import Tokenizer

    arch = platform.machine().lower()
    variant = "model_quint8_avx2.onnx" if arch in {"x86_64", "amd64"} else "model.onnx"

    def download(filename):
        return hf_hub_download(TEXT_MODEL, filename, revision=TEXT_REVISION)

    options = SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    session = InferenceSession(download(f"onnx/{variant}"), sess_options=options,
                               providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(download("tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    projection = load_file(download("2_Dense/model.safetensors"))["linear.weight"]
    return session, tokenizer, projection


def encode_text(query: str) -> np.ndarray:
    session, tokenizer, projection = load_text_encoder()
    tokens = tokenizer.encode(query)
    mask = np.asarray([tokens.attention_mask], dtype=np.int64)
    hidden = session.run(["last_hidden_state"], {
        "input_ids": np.asarray([tokens.ids], dtype=np.int64),
        "attention_mask": mask,
    })[0]
    pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    return unit_vector((projection @ pooled[0]).astype(np.float32))


@lru_cache(maxsize=1)
def load_image_encoder():
    import open_clip

    # This student model was aligned to OpenAI's CLIP rather than LAION CLIP.
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", force_quick_gelu=True,
        device="cpu", precision="fp32",
    )
    return model.visual.eval(), preprocess


@lru_cache(maxsize=256)
def encode_visual(path: Path, modification_ns: int) -> np.ndarray:
    import torch

    from scripts.embed_visuals import prepare_image

    encoder, preprocess = load_image_encoder()
    with prepare_image(path) as image, torch.inference_mode():
        pixels = preprocess(image).unsqueeze(0)
        vector = encoder(pixels)[0].numpy()
    return unit_vector(vector)


def multilingual_page_order(query: str, hits: list) -> list[int]:
    from scripts.library import local_asset

    image_paths = []
    for hit in hits:
        try:
            path = local_asset(hit.metadata.get("image_path") or "")
        except ValueError:
            continue
        image_paths.append((hit.metadata["page"], path))
    if not image_paths:
        return []

    text_vector = encode_text(query)
    scored = [
        (page, float(encode_visual(path, path.stat().st_mtime_ns) @ text_vector))
        for page, path in image_paths
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return list(dict.fromkeys(page for page, _ in scored))
