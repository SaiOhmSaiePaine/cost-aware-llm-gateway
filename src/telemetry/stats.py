"""Unified in-process request ledger and Prometheus metric recorder."""
from pydantic import BaseModel, Field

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
        self, route: str, latency_ms: float, saved_usd: float, breaker_state: str, *, user: str = "anonymous"
    ) -> None:
        self.total_requests += 1
        self.cache_hits += 1
        self.add_savings(saved_usd)
        REQUESTS_TOTAL.labels(route_target=route, cache_hit="true", failover="false", user=user).inc()
        REQUEST_LATENCY_SECONDS.labels(route_target=route).observe(latency_ms / 1000.0)
        set_breaker_state(breaker_state)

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
        if route == "CLOUD":
            self.cloud_routed_calls += 1
        else:
            self.local_routed_calls += 1
            self.add_savings(saved_usd)
            if failover:
                self.failover_saves += 1
        REQUESTS_TOTAL.labels(
            route_target=route, cache_hit="false", failover=str(failover).lower(), user=user
        ).inc()
        REQUEST_LATENCY_SECONDS.labels(route_target=route).observe(latency_ms / 1000.0)
        set_breaker_state(breaker_state)

    def record_upstream_error(self, breaker_state: str = "OPEN", *, user: str = "anonymous") -> None:
        self.total_requests += 1
        self.upstream_errors += 1
        UPSTREAM_ERRORS_TOTAL.inc()
        REQUESTS_TOTAL.labels(route_target="UPSTREAM_ERROR", cache_hit="false", failover="true", user=user).inc()
        set_breaker_state(breaker_state)

    def record_rate_limit(self, route: str = "RATE_LIMITED", *, user: str = "anonymous") -> None:
        self.total_requests += 1
        self.rate_limited_requests += 1
        REQUESTS_TOTAL.labels(route_target=route, cache_hit="false", failover="false", user=user).inc()
