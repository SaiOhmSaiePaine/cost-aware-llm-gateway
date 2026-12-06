"""ONNX Runtime embedder (FastEmbed) producing normalized Redis-ready float32 vectors."""
import asyncio
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any

import numpy as np
from fastembed import TextEmbedding

from src.routing.classifier import (
    COMPLEX_PROTOTYPES,
    SIMPLE_PROTOTYPES,
    SemanticCentroids,
    build_semantic_centroids,
)

logger = logging.getLogger(__name__)
_LRU_MAXSIZE = 1024
_MAX_EMBED_CHARS = 2000
_EMBED_HEAD_CHARS = 800
_MAX_BATCH_SIZE = 8


def _normalize_key(text: str) -> str:
    return " ".join(text.strip().lower().split())


def slice_for_embed(text: str, max_chars: int = _MAX_EMBED_CHARS) -> str:
    """Keep head + tail on long prompts so the final user question is never truncated away."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    if max_chars <= 2:
        return text[:max_chars]
    head = min(_EMBED_HEAD_CHARS, max_chars // 2)
    tail = max_chars - head - 1
    return f"{text[:head]}\n{text[-tail:]}" if tail > 0 else text[:max_chars]


class OnnxEmbedder:
    """Thin wrapper around FastEmbed that returns normalized float32 bytes with a thread-safe LRU cache."""

    def __init__(
        self,
        model_name: str,
        expected_dim: int,
        model: Any = None,
        cache_dir: str | None = ".cache/fastembed",
    ) -> None:
        self._model_name = model_name
        self._expected_dim = expected_dim
        self._cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or cache_dir
        self._model = model
        if self._model is None:
            try:
                self._model = TextEmbedding(model_name=model_name, cache_dir=self._cache_dir, threads=2)
            except Exception as exc:
                logger.warning("embedder_init_failed_lexical_fallback", extra={"error": str(exc)})
                self._model = None
        self._healthy = self._model is not None
        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        # OrderedDict (not lru_cache) so aembed can serve hits on the event loop without asyncio.to_thread
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self._last_used_at: float = time.monotonic()
        self._pending: dict[str, asyncio.Future[bytes]] = {}
        self._flush_task: asyncio.Task[None] | None = None
        self._keep_alive_task: asyncio.Task[None] | None = None

    @property
    def is_ready(self) -> bool:
        """True when the local ONNX embedding runtime loaded and passed its most recent inference."""
        return self._model is not None and self._healthy

    @property
    def model_name(self) -> str:
        return self._model_name

    def _get_cached(self, key: str) -> bytes | None:
        with self._cache_lock:
            if (vec := self._cache.get(key)) is not None:
                self._cache.move_to_end(key)
            return vec

    def _put_cached(self, items: dict[str, bytes]) -> None:
        with self._cache_lock:
            for key, vec in items.items():
                self._cache[key] = vec
                self._cache.move_to_end(key)
                if len(self._cache) > _LRU_MAXSIZE:
                    self._cache.popitem(last=False)

    def embed_batch(self, keys: list[str]) -> list[bytes]:
        """Synchronously embed pre-normalized keys in one batched ONNX pass, returning unit float32 bytes."""
        results: dict[str, bytes] = {}
        for k in keys:
            if (hit := self._get_cached(k)) is not None:
                results[k] = hit

        uncached = list(dict.fromkeys(k for k in keys if k not in results))
        if uncached:
            with self._lock:
                still_missing: list[str] = []
                for k in uncached:
                    if (hit := self._get_cached(k)) is not None:
                        results[k] = hit
                    else:
                        still_missing.append(k)
                if still_missing:
                    if self._model is None:
                        raise RuntimeError("ONNX embedding model is unavailable")
                    try:
                        raw_vecs = list(self._model.embed(still_missing))
                    except Exception:
                        self._healthy = False
                        raise
                    self._healthy = True
                    self._last_used_at = time.monotonic()
                    new_entries: dict[str, bytes] = {}
                    for k, raw in zip(still_missing, raw_vecs, strict=True):
                        vector = np.asarray(raw, dtype=np.float32)
                        if vector.shape[0] != self._expected_dim:
                            raise ValueError(f"Embedding dim {vector.shape[0]} != expected {self._expected_dim}")
                        norm = float(np.linalg.norm(vector))
                        if norm > 0.0 and np.isfinite(norm):
                            vector = vector / norm
                        vec = vector.tobytes()
                        results[k] = vec
                        new_entries[k] = vec
                    self._put_cached(new_entries)
        return [results[k] for k in keys]

    def _on_flush_done(self, task: asyncio.Task[None]) -> None:
        # Runs even if the task is cancelled before its coroutine enters try/finally.
        if self._flush_task is task:
            self._flush_task = None
        if task.cancelled() or task.exception() is not None:
            for fut in self._pending.values():
                if not fut.done():
                    fut.cancel()
            self._pending.clear()

    async def _flush_batch(self) -> None:
        batch: dict[str, asyncio.Future[bytes]] = {}
        try:
            await asyncio.sleep(0)
            while self._pending:
                keys = list(self._pending.keys())[:_MAX_BATCH_SIZE]
                batch = {k: self._pending.pop(k) for k in keys}
                try:
                    vectors = await asyncio.to_thread(self.embed_batch, keys)
                except Exception as exc:
                    for fut in batch.values():
                        if not fut.done():
                            # Consume exception if all shielded waiters already cancelled/disconnected.
                            fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
                            fut.set_exception(exc)
                    batch = {}
                    continue
                for fut, vec in zip(batch.values(), vectors, strict=True):
                    if not fut.done():
                        fut.set_result(vec)
                batch = {}
        except BaseException:
            for fut in (*batch.values(), *self._pending.values()):
                if not fut.done():
                    fut.cancel()
            self._pending.clear()
            raise

    async def aembed(self, text: str) -> bytes:
        """Return immediately from memory on LRU hit; micro-batch concurrent ONNX misses off the loop."""
        key = slice_for_embed(_normalize_key(text))
        if (hit := self._get_cached(key)) is not None:
            return hit
        if self._model is None:
            raise RuntimeError("ONNX embedding model is unavailable")
        fut = self._pending.get(key)
        if fut is None or fut.done():
            fut = asyncio.get_running_loop().create_future()
            self._pending[key] = fut
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.create_task(self._flush_batch())
            self._flush_task.add_done_callback(self._on_flush_done)
        return await asyncio.shield(fut)

    def _touch_model(self) -> None:
        if self._model is None:
            return
        with self._lock:
            next(iter(self._model.embed(["ok"])))

    async def _run_keep_alive(self) -> None:
        try:
            await asyncio.to_thread(self._touch_model)
            self._healthy = True
        except Exception as exc:
            self._healthy = False
            logger.warning("embedder_keep_alive_failed", extra={"error": str(exc)})

    async def keep_alive(self, max_idle_seconds: float = 60.0, *, block: bool = False) -> None:
        """Keep ONNX pages hot when idle; non-blocking by default so /health never stalls healthchecks."""
        if self._model is None or (time.monotonic() - self._last_used_at) < max_idle_seconds:
            return
        self._last_used_at = time.monotonic()
        if block:
            await self._run_keep_alive()
            return
        if self._keep_alive_task is None or self._keep_alive_task.done():
            self._keep_alive_task = asyncio.create_task(self._run_keep_alive())

    def warmup(self, *, build_centroids: bool = True) -> SemanticCentroids | None:
        """Warm ONNX Runtime; optionally build Complex/Simple prototype centroids for non-probe models."""
        if self._model is None:
            return None
        try:
            with self._lock:
                if not build_centroids:
                    next(iter(self._model.embed(["ok"])))
                    self._healthy = True
                    self._last_used_at = time.monotonic()
                    logger.info("embedder_ready", extra={"model": self._model_name, "dim": self._expected_dim})
                    return None
                complex_vecs = [
                    np.asarray(v, dtype=np.float32).tobytes()
                    for v in self._model.embed([_normalize_key(p) for p in COMPLEX_PROTOTYPES])
                ]
                simple_vecs = [
                    np.asarray(v, dtype=np.float32).tobytes()
                    for v in self._model.embed([_normalize_key(p) for p in SIMPLE_PROTOTYPES])
                ]
            self._healthy = True
            self._last_used_at = time.monotonic()
            centroids = build_semantic_centroids(complex_vecs, simple_vecs)
            logger.info("embedder_ready", extra={"model": self._model_name, "dim": self._expected_dim})
            return centroids
        except Exception as exc:
            self._healthy = False
            logger.warning("embedder_warmup_failed_lexical_fallback", extra={"error": str(exc)})
            return None
