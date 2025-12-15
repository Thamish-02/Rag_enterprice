"""
Enterprise-safe embedding client:
1. Try OpenRouter embeddings
2. If provider fails → fallback to local SentenceTransformer
"""

import os
import requests
from typing import List

OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_URL = "https://openrouter.ai/api/v1/embeddings"
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_EMBED_MODEL",
    "text-embedding-3-small"
)

_local_model = None


def _load_local_model():
    global _local_model
    if _local_model is not None:
        return _local_model

    from sentence_transformers import SentenceTransformer
    _local_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _local_model


def _openrouter_embed(texts: List[str]) -> List[List[float]]:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": OPENROUTER_MODEL,
        "input": texts,
    }

    resp = requests.post(
        OPENROUTER_URL,
        headers=headers,
        json=payload,
        timeout=30,
    )

    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text}")

    data = resp.json()

    if "error" in data:
        raise RuntimeError(data["error"])

    if "data" not in data:
        raise RuntimeError(f"Unexpected response: {data}")

    return [item["embedding"] for item in data["data"]]


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Always returns embeddings.
    OpenRouter → fallback to local model if provider fails.
    """
    if False and OPENROUTER_KEY:
        try:
            return _openrouter_embed(texts)
        except Exception as e:
            print("⚠️ OpenRouter failed, falling back to local embeddings.")
            print("   Reason:", e)

    model = _load_local_model()
    vecs = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vecs.tolist()
