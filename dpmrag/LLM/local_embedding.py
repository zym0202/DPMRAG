from functools import lru_cache
from threading import RLock

from sentence_transformers import SentenceTransformer, models


_default_model_path = "sentence-transformers/all-MiniLM-L6-v2"
_load_lock = RLock()


def configure_embedding_model(model_path):
    """Select the local embedding model shared by construction and retrieval."""
    global _default_model_path
    _default_model_path = str(model_path)


@lru_cache(maxsize=2)
def _load_model(model_path):
    encoder = models.Transformer(model_path)
    pooling = models.Pooling(encoder.get_word_embedding_dimension())
    return SentenceTransformer(modules=[encoder, pooling])


def get_embedding_model(model_path=None):
    """Load each configured model once per process and reuse it."""
    with _load_lock:
        return _load_model(str(model_path or _default_model_path))
