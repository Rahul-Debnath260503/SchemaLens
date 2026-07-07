from __future__ import annotations

import logging
from typing import List, Sequence

import numpy as np

from schemalens.config import SchemaLensSettings
from schemalens.errors import ProviderError


LOGGER = logging.getLogger(__name__)


def normalize_vectors(values: np.ndarray) -> np.ndarray:
    vectors = np.asarray(values, dtype="float32")
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class HuggingFaceEmbedder:
    def __init__(self, settings: SchemaLensSettings) -> None:
        self.settings = settings
        self.model = settings.huggingface_embedding_model

    def embed(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype="float32")
        if not self.settings.huggingface_api_key:
            raise ProviderError("HUGGINGFACE_API_KEY is not configured")
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise ProviderError(
                "huggingface-hub is not installed; run pip install -r requirements.txt"
            ) from exc

        client = InferenceClient(
            provider=self.settings.huggingface_provider,
            api_key=self.settings.huggingface_api_key,
            timeout=self.settings.request_timeout,
        )
        batches: List[np.ndarray] = []
        for offset in range(0, len(texts), batch_size):
            batch = list(texts[offset : offset + batch_size])
            LOGGER.info(
                "Embedding chunks %s-%s of %s",
                offset + 1,
                min(offset + len(batch), len(texts)),
                len(texts),
            )
            try:
                result = client.feature_extraction(
                    batch,
                    model=self.model,
                    normalize=True,
                    truncate=True,
                )
            except Exception as exc:
                raise ProviderError(
                    f"Hugging Face embedding request failed: {exc}"
                ) from exc
            array = np.asarray(result, dtype="float32")
            if array.ndim == 3:
                array = array.mean(axis=1)
            if array.ndim == 1 and len(batch) == 1:
                array = array.reshape(1, -1)
            if array.ndim != 2 or array.shape[0] != len(batch):
                raise ProviderError(
                    "Hugging Face returned an unexpected embedding shape: "
                    f"{array.shape} for batch size {len(batch)}"
                )
            batches.append(normalize_vectors(array))
        dimensions = {batch.shape[1] for batch in batches}
        if len(dimensions) != 1:
            raise ProviderError("Embedding dimensions changed between batches")
        return np.vstack(batches).astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text], batch_size=1)[0]

