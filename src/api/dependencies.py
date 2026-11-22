"""Dependency-injection container built once in the FastAPI lifespan, plus user auth/rate limit."""
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from redis.asyncio import Redis

from src.cache.embedder import OnnxEmbedder
from src.cache.semantic_cache import SemanticCache
from src.config import Settings
from src.routing.router import ModelRouter
from src.telemetry.stats import GatewayStats


_MAX_TRACKED_USERS = 64


# shortcut: single-worker in-memory token bucket; move to Redis when running --workers > 1
class TokenBucketLimiter:
    """Per-user token-bucket rate limiter."""

    def __init__(
        self,
        rate_per_minute: int,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate_per_sec = rate_per_minute / 60.0
        self._burst = float(burst)
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, user: str) -> bool:
        now = self._clock()
        if user not in self._buckets and len(self._buckets) >= _MAX_TRACKED_USERS:
            # Drop idle buckets already refilled to full before overflowing new visitors into "anonymous".
            for k in [
                k for k, (t, last) in self._buckets.items() if t + max(0.0, now - last) * self._rate_per_sec >= self._burst
            ]:
                del self._buckets[k]
            if len(self._buckets) >= _MAX_TRACKED_USERS:
                user = "anonymous"
        tokens, last = self._buckets.get(user, (self._burst, now))
        tokens = min(self._burst, tokens + max(0.0, now - last) * self._rate_per_sec)
        if tokens < 1.0:
            self._buckets[user] = (tokens, now)
            return False
        self._buckets[user] = (tokens - 1.0, now)
        return True


@dataclass(slots=True)
class GatewayServices:
    settings: Settings
    redis: Redis
    embedder: OnnxEmbedder
    cache: SemanticCache
    router: ModelRouter
    stats: GatewayStats
    limiter: TokenBucketLimiter


def get_services(request: Request) -> GatewayServices:
    """FastAPI dependency returning the shared, pooled service container."""
    services: GatewayServices = request.app.state.services
    return services


def _extract_api_key(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return request.headers.get("X-API-Key", "").strip()


def authenticate(
    request: Request,
    services: Annotated[GatewayServices, Depends(get_services)],
) -> str:
    """Return the user mapped to a valid API key, or "anonymous" when API_KEYS is empty (auth off)."""
    api_keys = services.settings.api_keys
    if not api_keys:
        return "anonymous"
    key = _extract_api_key(request)
    if key:
        for stored_key, user in api_keys.items():
            if secrets.compare_digest(key, stored_key):
                return user
    raise HTTPException(status_code=401, detail="Invalid or missing API key.")


def authenticate_admin(
    request: Request,
    services: Annotated[GatewayServices, Depends(get_services)],
) -> None:
    """Guard /v1/admin/stats and /metrics with ADMIN_API_KEY (never accept chat tenant keys)."""
    admin_key = services.settings.admin_api_key
    if admin_key is None:
        if services.settings.api_keys:
            raise HTTPException(status_code=403, detail="Admin endpoints require ADMIN_API_KEY when API_KEYS is set.")
        return
    key = _extract_api_key(request)
    if not key or not secrets.compare_digest(key, admin_key.get_secret_value()):
        raise HTTPException(status_code=401, detail="Invalid or missing admin API key.")


def authenticate_and_rate_limit(
    request: Request,
    services: Annotated[GatewayServices, Depends(get_services)],
) -> str:
    """Authenticate, then enforce the token bucket per user (or per client IP when auth is off)."""
    user = authenticate(request, services)
    # No trusted identity without keys, so throttle by IP; behind a proxy run uvicorn --proxy-headers.
    bucket = user if services.settings.api_keys else (request.client.host if request.client else "anonymous")
    request.state.user = user
    if not services.limiter.allow(bucket):
        services.stats.record_rate_limit("RATE_LIMITED", user=user)
        raise HTTPException(status_code=429, detail="Rate limit exceeded.")
    return user
