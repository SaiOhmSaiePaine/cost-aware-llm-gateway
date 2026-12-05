"""Unified in-process request ledger and Prometheus metric recorder."""
from collections import deque
from datetime import datetime, timezone

from pydantic import BaseModel, Field, PrivateAttr

from src.routing.classifier import ComplexityBreakdown
from src.telemetry.metrics import (
    COST_SAVED_USD_TOTAL,
    GUARDRAIL_BLOCKS_TOTAL,
    ONNX_EMBED_LATENCY_SECONDS,
    REQUEST_LATENCY_SECONDS,
    REQUESTS_TOTAL,
    TOKENS_TOTAL,
    UPSTREAM_ERRORS_TOTAL,
    set_breaker_state,
)

_RECENT_MAXLEN = 30


class RecentRequest(BaseModel):
    """Lightweight trace metadata for one processed request (no raw prompt text)."""

    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    route: str
    model: str | None = None
    status_code: int = 200
    latency_ms: float = 0.0
    onnx_embed_ms: float | None = None
    cache_hit: bool = False
    failover_triggered: bool = False
    guardrail_blocked: bool = False
    circuit_breaker_state: str | None = None
    complexity_score: float | None = None
    complexity_breakdown: ComplexityBreakdown | None = None
    similarity_score: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    saved_usd: float = 0.0
    user: str = "anonymous"


# shortcut: single-worker in-memory fields alongside Prometheus collectors; aggregate via Prometheus when --workers > 1
class GatewayStats(BaseModel):
    total_requests: int = 0
    cache_hits: int = 0
    guardrail_blocks: int = 0
    local_routed_calls: int = 0
    cloud_routed_calls: int = 0
    failover_saves: int = 0
    upstream_errors: int = 0
    rate_limited_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    money_saved_usd: float = 0.0
    user_costs_usd: dict[str, float] = Field(default_factory=dict)
    avg_latency_ms_by_tier: dict[str, float] = Field(default_factory=dict)
    _latency_totals: dict[str, tuple[float, int]] = PrivateAttr(default_factory=dict)
    _recent: deque[RecentRequest] = PrivateAttr(default_factory=lambda: deque(maxlen=_RECENT_MAXLEN))

    def _record_tier_latency(self, tier: str, latency_ms: float) -> None:
        total, count = self._latency_totals.get(tier, (0.0, 0))
        total, count = total + latency_ms, count + 1
        self._latency_totals[tier] = (total, count)
        self.avg_latency_ms_by_tier[tier] = round(total / count, 2)

    def recent_requests(self) -> list[RecentRequest]:
        """Return up to 30 most recent request traces, newest first."""
        return list(self._recent)

    def add_savings(self, amount_usd: float) -> None:
        saved = max(0.0, amount_usd)
        self.money_saved_usd = round(self.money_saved_usd + saved, 6)
        if saved > 0.0:
            COST_SAVED_USD_TOTAL.inc(saved)

    def record_embed(self, embed_ms: float | None) -> None:
        if embed_ms is not None:
            ONNX_EMBED_LATENCY_SECONDS.observe(embed_ms / 1000.0)

    def record_guardrail_block(self) -> None:
        self.guardrail_blocks += 1
        GUARDRAIL_BLOCKS_TOTAL.inc()

    def record_cache_hit(
        self,
        route: str,
        latency_ms: float,
        saved_usd: float,
        breaker_state: str,
        *,
        user: str = "anonymous",
        model: str | None = None,
        onnx_embed_ms: float | None = None,
        complexity_score: float | None = None,
        complexity_breakdown: ComplexityBreakdown | None = None,
        similarity_score: float | None = None,
    ) -> None:
        self.total_requests += 1
        self.cache_hits += 1
        self._record_tier_latency("CACHE", latency_ms)
        self.add_savings(saved_usd)
        REQUESTS_TOTAL.labels(route_target=route, cache_hit="true", failover="false", user=user).inc()
        REQUEST_LATENCY_SECONDS.labels(route_target=route).observe(latency_ms / 1000.0)
        set_breaker_state(breaker_state)
        self._recent.appendleft(
            RecentRequest(
                route=route,
                model=model or route,
                latency_ms=latency_ms,
                onnx_embed_ms=onnx_embed_ms,
                cache_hit=True,
                circuit_breaker_state=breaker_state,
                complexity_score=complexity_score,
                complexity_breakdown=complexity_breakdown,
                similarity_score=similarity_score,
                saved_usd=round(max(0.0, saved_usd), 6),
                user=user,
            )
        )

    def record_dispatch(
        self,
        route: str,
        latency_ms: float,
        saved_usd: float,
        breaker_state: str,
        *,
        failover: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        user: str = "anonymous",
        model: str | None = None,
        onnx_embed_ms: float | None = None,
        complexity_score: float | None = None,
        complexity_breakdown: ComplexityBreakdown | None = None,
        similarity_score: float | None = None,
        guardrail_blocked: bool = False,
    ) -> None:
        self.total_requests += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_cost_usd = round(self.total_cost_usd + cost_usd, 6)
        self.user_costs_usd[user] = round(self.user_costs_usd.get(user, 0.0) + cost_usd, 6)
        if prompt_tokens > 0:
            TOKENS_TOTAL.labels(route=route, kind="prompt", user=user).inc(prompt_tokens)
        if completion_tokens > 0:
            TOKENS_TOTAL.labels(route=route, kind="completion", user=user).inc(completion_tokens)
        recorded_saved = 0.0
        if route == "CLOUD":
            self.cloud_routed_calls += 1
            self._record_tier_latency("CLOUD", latency_ms)
        else:
            self.local_routed_calls += 1
            tier = "FAILOVER" if route == "LOCAL_AUTO_FAILOVER_FROM_CLOUD" else "LOCAL"
            self._record_tier_latency(tier, latency_ms)
            self.add_savings(saved_usd)
            recorded_saved = round(max(0.0, saved_usd), 6)
            if failover:
                self.failover_saves += 1
        REQUESTS_TOTAL.labels(
            route_target=route, cache_hit="false", failover=str(failover).lower(), user=user
        ).inc()
        REQUEST_LATENCY_SECONDS.labels(route_target=route).observe(latency_ms / 1000.0)
        set_breaker_state(breaker_state)
        self._recent.appendleft(
            RecentRequest(
                route=route,
                model=model,
                latency_ms=latency_ms,
                onnx_embed_ms=onnx_embed_ms,
                failover_triggered=failover,
                guardrail_blocked=guardrail_blocked,
                circuit_breaker_state=breaker_state,
                complexity_score=complexity_score,
                complexity_breakdown=complexity_breakdown,
                similarity_score=similarity_score,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
                saved_usd=recorded_saved,
                user=user,
            )
        )

    def record_upstream_error(
        self,
        breaker_state: str = "OPEN",
        *,
        user: str = "anonymous",
        failover: bool = True,
        latency_ms: float = 0.0,
    ) -> None:
        self.total_requests += 1
        self.upstream_errors += 1
        UPSTREAM_ERRORS_TOTAL.inc()
        REQUESTS_TOTAL.labels(
            route_target="UPSTREAM_ERROR", cache_hit="false", failover=str(failover).lower(), user=user
        ).inc()
        set_breaker_state(breaker_state)
        self._recent.appendleft(
            RecentRequest(
                route="UPSTREAM_ERROR",
                status_code=503,
                latency_ms=latency_ms,
                failover_triggered=failover,
                circuit_breaker_state=breaker_state,
                user=user,
            )
        )

    def record_rate_limit(self, route: str = "RATE_LIMITED", *, user: str = "anonymous") -> None:
        self.total_requests += 1
        self.rate_limited_requests += 1
        REQUESTS_TOTAL.labels(route_target=route, cache_hit="false", failover="false", user=user).inc()
        self._recent.appendleft(RecentRequest(route=route, status_code=429, user=user))
