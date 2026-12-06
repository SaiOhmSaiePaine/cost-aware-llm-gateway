"""Routing policy engine: complexity tier -> backend, with circuit-breaker failover."""
import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from src.client.base import ChatTurn, LLMClient, LLMResult, UpstreamError
from src.config import Settings
from src.routing.circuit_breaker import BreakerState, CircuitBreaker
from src.routing.classifier import (
    ComplexityResult,
    RouteTier,
    RouterProbe,
    SemanticCentroids,
    score_prompt_complexity,
)

logger = logging.getLogger(__name__)


class RouteTarget(StrEnum):
    """Low-cardinality route labels (safe for headers and future Prometheus labels)."""

    CACHE = "REDIS_VECTOR_CACHE"
    LOCAL = "LOCAL"
    CLOUD = "CLOUD"
    LOCAL_FAILOVER = "LOCAL_AUTO_FAILOVER_FROM_CLOUD"
    LOCAL_CIRCUIT_OPEN = "LOCAL_CIRCUIT_OPEN_FALLBACK"


@dataclass(frozen=True, slots=True)
class DispatchResult:
    result: LLMResult
    route: RouteTarget
    cost_usd: float

    @property
    def failover_triggered(self) -> bool:
        return self.route in (RouteTarget.LOCAL_FAILOVER, RouteTarget.LOCAL_CIRCUIT_OPEN)


class LocalOverloadedError(Exception):
    """Raised when the local model concurrency slots and queue are full."""


class ModelRouter:
    """Decides the tier for a prompt and executes it with graceful degradation."""

    def __init__(
        self,
        local: LLMClient,
        cloud: LLMClient,
        breaker: CircuitBreaker,
        settings: Settings,
        centroids: SemanticCentroids | None = None,
        probe: RouterProbe | None = None,
    ) -> None:
        self._local = local
        self._cloud = cloud
        self._breaker = breaker
        self._settings = settings
        self._centroids = centroids
        self._probe = probe
        self._local_sem = asyncio.Semaphore(settings.local_max_concurrent)
        self._cloud_sem = asyncio.Semaphore(settings.cloud_max_concurrent)
        self._local_in_flight = 0
        self._fast_tier_status: Literal["unknown", "up", "down"] = "unknown"

    @property
    def breaker(self) -> CircuitBreaker:
        return self._breaker

    @property
    def fast_tier_status(self) -> Literal["unknown", "up", "down"]:
        return self._fast_tier_status

    def set_centroids(self, centroids: SemanticCentroids | None) -> None:
        self._centroids = centroids

    def set_probe(self, probe: RouterProbe | None) -> None:
        self._probe = probe

    def is_explicit_override(self, model: str) -> bool:
        return self._settings.allow_model_override and model.strip().lower() in {
            "local",
            "cloud",
            self._settings.local_model.lower(),
            self._settings.cloud_model.lower(),
        }

    def classify(
        self,
        prompt: str,
        vector: bytes | None = None,
        model: str = "auto-router",
        *,
        system_prompt: str = "",
        turn_count: int = 1,
    ) -> ComplexityResult:
        result = score_prompt_complexity(
            prompt,
            threshold=self._settings.complexity_threshold,
            vector=vector,
            centroids=self._centroids,
            probe=self._probe,
            system_prompt=system_prompt,
            turn_count=turn_count,
        )
        if not self._settings.allow_model_override:
            return result
        target = model.strip().lower()
        
        if target in {"local", self._settings.local_model.lower()}:
            return result.model_copy(update={"tier": RouteTier.LOCAL_SMALL})
        
        if target in {"cloud", self._settings.cloud_model.lower()}:
            return result.model_copy(update={"tier": RouteTier.CLOUD_FRONTIER})
        
        return result

    async def close(self) -> None:
        """Release pooled HTTP connections held by the model clients."""
        await self._local.aclose()
        await self._cloud.aclose()

    async def dispatch(
        self,
        messages: Sequence[ChatTurn],
        tier: RouteTier,
        simulate_cloud_outage: bool = False,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> DispatchResult:
        """Run the request. Raises UpstreamError only if every eligible backend failed."""
        if tier is RouteTier.LOCAL_SMALL:
            return await self._run_local(
                messages, RouteTarget.LOCAL, max_tokens=max_tokens, temperature=temperature
            )
        return await self._run_cloud_with_failover(
            messages, simulate_cloud_outage, max_tokens=max_tokens, temperature=temperature
        )

    async def _run_local(
        self,
        messages: Sequence[ChatTurn],
        route: RouteTarget,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> DispatchResult:
        if self._local_in_flight >= self._settings.local_max_concurrent + self._settings.local_max_queue:
            raise LocalOverloadedError("Local model queue is full; try again shortly.")
        self._local_in_flight += 1
        try:
            async with self._local_sem:
                result = await self._local.complete(messages, max_tokens=max_tokens, temperature=temperature)
        except UpstreamError as exc:
            self._fast_tier_status = "down"
            exc.failover_attempted = route is not RouteTarget.LOCAL
            raise
        finally:
            self._local_in_flight -= 1
        self._fast_tier_status = "up"
        cost_usd = self._settings.local_token_cost(result.prompt_tokens, result.completion_tokens)
        return DispatchResult(result=result, route=route, cost_usd=cost_usd)

    async def _run_cloud_with_failover(
        self,
        messages: Sequence[ChatTurn],
        simulate_cloud_outage: bool,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> DispatchResult:
        if self._breaker.state is BreakerState.OPEN:
            logger.info("circuit_open_bypass", extra={"state": self._breaker.state})
            return await self._run_local(
                messages, RouteTarget.LOCAL_CIRCUIT_OPEN, max_tokens=max_tokens, temperature=temperature
            )
        if simulate_cloud_outage:
            logger.warning(
                "cloud_failover",
                extra={
                    "error": f"[{self._cloud.name}] Simulated Cloud API Outage (503 Service Unavailable)",
                    "failures": self._breaker.failure_count,
                    "threshold": self._settings.breaker_failure_threshold,
                    "state": self._breaker.state,
                },
            )
            return await self._run_local(
                messages, RouteTarget.LOCAL_FAILOVER, max_tokens=max_tokens, temperature=temperature
            )

        result: LLMResult | None = None
        try:
            async with self._cloud_sem:
                if self._breaker.allow_request():
                    try:
                        result = await self._cloud.complete(
                            messages, max_tokens=max_tokens, temperature=temperature
                        )
                    except UpstreamError:
                        self._breaker.record_failure()
                        raise
                    except BaseException:
                        self._breaker.release_probe()
                        raise
                    self._breaker.record_success()
        except UpstreamError as exc:
            logger.warning(
                "cloud_failover",
                extra={
                    "error": str(exc),
                    "failures": self._breaker.failure_count,
                    "threshold": self._settings.breaker_failure_threshold,
                    "state": self._breaker.state,
                },
            )
            return await self._run_local(
                messages, RouteTarget.LOCAL_FAILOVER, max_tokens=max_tokens, temperature=temperature
            )

        if result is None:
            logger.info("circuit_open_bypass", extra={"state": self._breaker.state})
            return await self._run_local(
                messages, RouteTarget.LOCAL_CIRCUIT_OPEN, max_tokens=max_tokens, temperature=temperature
            )

        cost_usd = self._settings.cloud_token_cost(result.prompt_tokens, result.completion_tokens)
        return DispatchResult(result=result, route=RouteTarget.CLOUD, cost_usd=cost_usd)
