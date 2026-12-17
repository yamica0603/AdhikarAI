"""Client for BharatGen Param 2 Embedding API (`param2-embedding`)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
import requests
from dotenv import load_dotenv

DEFAULT_MODEL = "param2-embedding"
DEFAULT_QUERY_INSTRUCTION = (
    "Retrieve relevant Indian legal statutes, court cases, and citizen rights "
    "provisions for the user query."
)


def _load_env() -> None:
    """Load environment variables from the repository .env file."""
    repo_root = Path(__file__).resolve().parent.parent
    env_path = repo_root / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 embeddings."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-12)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class Param2Embedder:
    """Thin client around the BharatGen `/v1/embeddings` endpoint for Param 2 Embedding."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
        timeout: int = 60,
        max_retries: int = 4,
    ) -> None:
        _load_env()
        self.api_key = api_key or os.getenv("BHARATGEN_API_KEY", "").strip()
        self.api_url = api_url or os.getenv("BHARATGEN_API_URL", "").strip()
        if not self.api_key or not self.api_url:
            raise ValueError(
                "BHARATGEN_API_KEY and BHARATGEN_API_URL must be set in .env or environment."
            )
        self.model = model
        self.query_instruction = query_instruction
        self.timeout = timeout
        self.max_retries = max_retries
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        )

    def _post_batch(
        self,
        batch: List[str],
        is_query: bool,
        instruction: Optional[str],
    ) -> np.ndarray:
        payload: dict = {
            "model": self.model,
            "input": batch,
        }
        if is_query:
            payload["instruction"] = instruction or self.query_instruction

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._session.post(self.api_url, json=payload, timeout=self.timeout)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(
                        f"HTTP {resp.status_code}: {resp.text[:300]}", response=resp
                    )
                resp.raise_for_status()
                body = resp.json()
                data = sorted(body["data"], key=lambda item: item.get("index", 0))
                return np.asarray([item["embedding"] for item in data], dtype=np.float32)
            except (requests.RequestException, KeyError, ValueError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
        raise RuntimeError(f"BharatGen embedding request failed after retries: {last_err}")

    def embed(
        self,
        texts: Union[str, Sequence[str]],
        is_query: bool = False,
        instruction: Optional[str] = None,
        batch_size: int = 32,
        normalize: bool = True,
        max_chars: int = 4000,
    ) -> np.ndarray:
        """Embed a single text or sequence of texts using Param 2 Embedding."""
        single_input = isinstance(texts, str)
        items = [texts] if single_input else list(texts)
        if not items:
            return np.empty((0, 0), dtype=np.float32)

        cleaned = [(t.strip() or " ")[:max_chars] for t in items]
        chunks: List[np.ndarray] = []
        for start in range(0, len(cleaned), batch_size):
            batch = cleaned[start : start + batch_size]
            chunks.append(self._post_batch(batch, is_query=is_query, instruction=instruction))

        vectors = np.vstack(chunks)
        if normalize:
            vectors = l2_normalize(vectors)
        return vectors[0] if single_input else vectors


def embed_texts(
    texts: Union[str, Sequence[str]],
    is_query: bool = False,
    batch_size: int = 32,
    normalize: bool = True,
) -> np.ndarray:
    """Convenience helper to embed texts with a default Param2Embedder instance."""
    return Param2Embedder().embed(
        texts, is_query=is_query, batch_size=batch_size, normalize=normalize
    )
