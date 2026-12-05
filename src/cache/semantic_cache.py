"""Async semantic cache: KNN lookup with guardrails, and fire-and-forget TTL writes."""
import hashlib
import logging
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


def _user_tag(user: str) -> str:
    # Fixed hex tag avoids RediSearch punctuation escaping and works for open-mode "".
    return hashlib.sha256(user.encode("utf-8")).hexdigest()[:16]


def _cache_key(prefix: str, user: str, route: str, system_prompt: str, prompt: str) -> str:
    # Deterministic key makes concurrent cold-cache writes idempotent instead of filling KNN slots with duplicates.
    raw = "\x00".join((user, route, _normalize_key(system_prompt), _normalize_key(prompt)))
    return f"{prefix}{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]}"


class SemanticCache:
    """Redis Stack HNSW-backed semantic cache. Never raises on Redis failure."""

    def __init__(self, client: Redis, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    @staticmethod
    def _build_query(user: str) -> Query:
        return (
            Query(f"(@user_tag:{{{_user_tag(user)}}})=>[KNN 10 @vector $vec AS vector_distance]")
            .sort_by("vector_distance")
            .return_fields("prompt", "system_prompt", "route", "user", "answer", "vector_distance")
            .paging(0, 10)
            .dialect(2)
        )

    async def lookup(
        self, prompt: str, vector: bytes, system_prompt: str = "", route: str = "", user: str = ""
    ) -> CacheLookupResult:
        """Inspect up to 10 nearest neighbors; return the first passing similarity, system/route/user isolation, and guardrails."""
        try:
            results = await self._client.ft(self._settings.cache_index_name).search(
                self._build_query(user), query_params={"vec": vector}
            )
        except ResponseError as exc:
            if "no such index" in str(exc).lower():
                await ensure_vector_index(self._client, self._settings)
            logger.warning("cache_lookup_bypassed", extra={"error": str(exc)})
            return _MISS
        except (RedisError, OSError) as exc:
            logger.warning("cache_lookup_bypassed", extra={"error": str(exc)})
            return _MISS

        if not results.docs:
            return _MISS

        norm_sys = _normalize_key(system_prompt)
        blocked: tuple[str, float] | None = None

        for doc in results.docs:
            similarity = 1.0 - float(doc.vector_distance)
            if similarity < self._settings.similarity_threshold:
                continue

            cached_sys = _normalize_key(_to_str(getattr(doc, "system_prompt", "") or ""))
            if cached_sys != norm_sys:
                continue

            cached_route = _to_str(getattr(doc, "route", "") or "")
            if route and cached_route != route:
                continue

            # Exact match, never skipped: "" is the shared open-mode cache, so tenants never see each other's entries.
            if _to_str(getattr(doc, "user", "") or "") != user:
                continue

            raw_prompt, raw_answer = getattr(doc, "prompt", None), getattr(doc, "answer", None)
            if raw_prompt is None or raw_answer is None:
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
        return _MISS

    async def store(
        self, prompt: str, answer: str, vector: bytes, system_prompt: str = "", route: str = "", user: str = ""
    ) -> None:
        """Write an entry with TTL in one round-trip. Intended to run as a background task."""
        key = _cache_key(self._settings.cache_key_prefix, user, route, system_prompt, prompt)
        try:
            async with self._client.pipeline(transaction=False) as pipe:
                pipe.hset(
                    key,
                    mapping={
                        "prompt": prompt,
                        "system_prompt": _normalize_key(system_prompt),
                        "route": route,
                        "user": user,
                        "user_tag": _user_tag(user),
                        "answer": answer,
                        "vector": vector,
                    },
                )
                pipe.expire(key, self._settings.cache_ttl_seconds)
                await pipe.execute()
        except (RedisError, OSError) as exc:
            logger.warning("cache_store_failed", extra={"error": str(exc)})
