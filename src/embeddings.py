"""Frozen sentence embeddings (no fine-tuning) with a simple disk cache."""
from pathlib import Path

import numpy as np

CACHE_DIR = Path("data/cache")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_model = None


def _get_model():
    """Load the pretrained model once and reuse it."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
        _model.max_seq_length = 512
    return _model


def embed_texts(texts, cache_name=None, batch_size=64):
    """Return L2-normalised embeddings of shape (n, 384). Cached as .npy if cache_name is given."""
    if cache_name:
        path = CACHE_DIR / (cache_name + ".npy")
        if path.exists():
            return np.load(path)
    model = _get_model()
    vecs = model.encode(list(texts), batch_size=batch_size,
                        show_progress_bar=True, normalize_embeddings=True)
    if cache_name:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
    return vecs
