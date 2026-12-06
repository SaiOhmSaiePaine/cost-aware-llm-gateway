"""Async semantic cache: O(1) exact fast path + pre-filtered HNSW KNN with guardrails."""
import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass

from redis.asyncio import Redis
from redis.commands.search.query import Query
from redis.exceptions import RedisError, ResponseError

from src.cache.embedder import _normalize_key
from src.cache.guardrails import passes_guardrails
from src.cache.redis_client import ensure_vector_index
from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CacheLookupResult:
    """Outcome of a semantic cache lookup."""

    hit: bool
    answer: str | None = None
    matched_prompt: str | None = None
    similarity: float | None = None
    guardrail_blocked: bool = False


_MISS = CacheLookupResult(hit=False)


def _to_str(value: str | bytes) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _tag_hash(value: str, length: int = 16) -> str:
    # Fixed hex tag prevents RediSearch punctuation escaping/injection and works cleanly for "".
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _user_tag(user: str) -> str:
    return _tag_hash(user, 16)


def _sys_tag(system_prompt: str) -> str:
    return _tag_hash(_normalize_key(system_prompt), 16)


def _route_tag(route: str) -> str:
    return _tag_hash(route, 8)


def _model_tag(embedding_model: str) -> str:
    return _tag_hash(embedding_model, 8)


def _cache_key(prefix: str, user: str, route: str, system_prompt: str, prompt: str) -> str:
    # Deterministic key enables O(1) exact HMGET and deduplicates concurrent cold writes.
    raw = "\x00".join((user, route, _normalize_key(system_prompt), _normalize_key(prompt)))
    return f"{prefix}{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]}"


class SemanticCache:
    """Redis Stack exact + HNSW-backed semantic cache. Never raises on Redis failure."""

    def __init__(self, client: Redis, settings: Settings) -> None:
        self._client = client
        self._settings = settings
        self._model_tag = _model_tag(settings.embedding_model)
        self._index_ready = True

    def set_index_ready(self, ready: bool) -> None:
        self._index_ready = ready

    def _build_query(
        self, user: str, system_prompt: str, routes: tuple[str, ...]
    ) -> Query:
        filters = [
            f"@user_tag:{{{_user_tag(user)}}}",
            f"@sys_tag:{{{_sys_tag(system_prompt)}}}",
            f"@model_tag:{{{self._model_tag}}}",
        ]
        if routes:
            route_union = "|".join(_route_tag(r) for r in routes)
            filters.append(f"@route_tag:{{{route_union}}}")
        filter_expr = " ".join(filters)
        return (
            Query(f"({filter_expr})=>[KNN 10 @vector $vec AS vector_distance]")
            .sort_by("vector_distance")
            .return_fields("prompt", "system_prompt", "route", "user", "answer", "vector_distance")
            .paging(0, 10)
            .dialect(2)
        )

    @staticmethod
    def _resolve_routes(route: str, allowed_routes: Sequence[str] | None) -> tuple[str, ...]:
        if allowed_routes is not None:
            return tuple(r for r in allowed_routes if r)
        return (route,) if route else ()

    async def _fetch_exact_rows(self, keys: list[str]) -> list[object]:
        if len(keys) == 1:
            return [await self._client.hmget(keys[0], "prompt", "answer", "user", "system_prompt", "route")]
        # Single Redis RTT when checking multiple allowed routes (e.g., CLOUD then LOCAL).
        async with self._client.pipeline(transaction=False) as pipe:
            for key in keys:
                pipe.hmget(key, "prompt", "answer", "user", "system_prompt", "route")
            rows = await pipe.execute()
        return rows if isinstance(rows, list) else []

    async def _lookup_exact(
        self, prompt: str, system_prompt: str, routes: tuple[str, ...], user: str
    ) -> CacheLookupResult | None:
        """O(1) deterministic hash lookup; fails closed on missing isolation metadata or prompt mismatch."""
        candidate_routes = routes if routes else ("",)
        keys = [
            _cache_key(self._settings.cache_key_prefix, user, r, system_prompt, prompt)
            for r in candidate_routes
        ]
        try:
            rows = await self._fetch_exact_rows(keys)
        except (RedisError, OSError) as exc:
            logger.warning("cache_exact_lookup_bypassed", extra={"error": str(exc)})
            return None

        norm_prompt = _normalize_key(prompt)
        norm_sys = _normalize_key(system_prompt)
        for fields in rows:
            if not isinstance(fields, (list, tuple)) or len(fields) < 5:
                continue
            # Fail closed: require all 5 isolation & payload fields to be present.
            if any(f is None for f in fields[:5]):
                continue
            stored_prompt = _to_str(fields[0])
            stored_answer = _to_str(fields[1])
            stored_user = _to_str(fields[2])
            stored_sys = _normalize_key(_to_str(fields[3]))
            stored_route = _to_str(fields[4])
            if stored_user != user or stored_sys != norm_sys:
                continue
            if routes and stored_route not in routes:
                continue
            # Guard against 96-bit key collision or key-format drift.
            if _normalize_key(stored_prompt) != norm_prompt:
                continue
            return CacheLookupResult(
                hit=True,
                answer=stored_answer,
                matched_prompt=stored_prompt,
                similarity=1.0,
            )
        return None

    async def lookup(
        self,
        prompt: str,
        vector: bytes | None,
        system_prompt: str = "",
        route: str = "",
        user: str = "",
        *,
        allowed_routes: Sequence[str] | None = None,
        semantic_lookup: bool = True,
    ) -> CacheLookupResult:
        """Check O(1) exact hash first, then inspect up to 10 pre-filtered HNSW neighbors with guardrails."""
        routes = self._resolve_routes(route, allowed_routes)

        exact = await self._lookup_exact(prompt, system_prompt, routes, user)
        if exact is not None:
            return exact

        if not semantic_lookup or vector is None:
            return _MISS

        if not self._index_ready:
            self._index_ready = await ensure_vector_index(self._client, self._settings)

        try:
            results = await self._client.ft(self._settings.cache_index_name).search(
                self._build_query(user, system_prompt, routes), query_params={"vec": vector}
            )
        except ResponseError as exc:
            if "no such index" in str(exc).lower():
                self._index_ready = await ensure_vector_index(self._client, self._settings)
            logger.warning("cache_lookup_bypassed", extra={"error": str(exc)})
            return _MISS
        except (RedisError, OSError) as exc:
            logger.warning("cache_lookup_bypassed", extra={"error": str(exc)})
            return _MISS

        if not results.docs:
            return _MISS

        norm_sys = _normalize_key(system_prompt)
        blocked: tuple[str, float] | None = None
        best_miss_similarity: float | None = None

        for doc in results.docs:
            cached_sys = _normalize_key(_to_str(getattr(doc, "system_prompt", "") or ""))
            if cached_sys != norm_sys:
                continue

            cached_route = _to_str(getattr(doc, "route", "") or "")
            if routes and cached_route not in routes:
                continue

            # Exact match, never skipped: "" is the shared open-mode cache, so tenants never see each other's entries.
            if _to_str(getattr(doc, "user", "") or "") != user:
                continue

            raw_prompt, raw_answer = getattr(doc, "prompt", None), getattr(doc, "answer", None)
            if raw_prompt is None or raw_answer is None:
                continue

            try:
                similarity = max(0.0, min(1.0, 1.0 - float(doc.vector_distance)))
            except (TypeError, ValueError, AttributeError):
                continue

            if similarity < self._settings.similarity_threshold:
                if best_miss_similarity is None or similarity > best_miss_similarity:
                    best_miss_similarity = similarity
                continue

            cached_prompt = _to_str(raw_prompt)
            if not passes_guardrails(prompt, cached_prompt):
                if blocked is None:
                    blocked = (cached_prompt, similarity)
                continue

            return CacheLookupResult(
                hit=True, answer=_to_str(raw_answer), matched_prompt=cached_prompt, similarity=similarity
            )

        if blocked is not None:
            logger.info("cache_guardrail_block", extra={"similarity": round(blocked[1], 3)})
            return CacheLookupResult(
                hit=False, matched_prompt=blocked[0], similarity=blocked[1], guardrail_blocked=True
            )
        return CacheLookupResult(hit=False, similarity=best_miss_similarity) if best_miss_similarity is not None else _MISS

    async def store(
        self,
        prompt: str,
        answer: str,
        vector: bytes | None,
        system_prompt: str = "",
        route: str = "",
        user: str = "",
    ) -> None:
        """Write an entry with TTL in one round-trip. Omit vector for >max-len prompts (exact-match only)."""
        key = _cache_key(self._settings.cache_key_prefix, user, route, system_prompt, prompt)
        mapping: dict[str, str | bytes] = {
            "prompt": prompt,
            "system_prompt": _normalize_key(system_prompt),
            "route": route,
            "user": user,
            "user_tag": _user_tag(user),
            "sys_tag": _sys_tag(system_prompt),
            "route_tag": _route_tag(route),
            "model_tag": self._model_tag,
            "answer": answer,
        }
        if vector is not None:
            mapping["vector"] = vector
        try:
            async with self._client.pipeline(transaction=False) as pipe:
                pipe.hset(key, mapping=mapping)
                pipe.expire(key, self._settings.cache_ttl_seconds)
                await pipe.execute()
        except (RedisError, OSError) as exc:
            logger.warning("cache_store_failed", extra={"error": str(exc)})
