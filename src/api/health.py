"""Health probe, admin stats, and Prometheus metrics endpoints."""
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel
from redis.exceptions import RedisError

from src.api.dependencies import GatewayServices, authenticate_admin, get_services
from src.telemetry.metrics import render_metrics, set_breaker_state
from src.telemetry.stats import GatewayStats, RecentRequest

router = APIRouter(tags=["ops"])
ServicesDep = Annotated[GatewayServices, Depends(get_services)]
AdminAuthDep = Annotated[None, Depends(authenticate_admin)]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    redis: Literal["up", "down"]
    embedder: Literal["up", "down"]
    circuit_breaker_state: str


class AdminStatsResponse(GatewayStats):
    circuit_breaker_state: str
    consecutive_cloud_failures: int
    fast_tier_status: Literal["unknown", "up", "down"]
    local_model: str
    cloud_model: str
    allow_outage_simulation: bool
    allow_model_override: bool
    complexity_threshold: float
    similarity_threshold: float


@router.get("/health", response_model=HealthResponse)
async def health(services: ServicesDep) -> HealthResponse:
    """Liveness is implied by any response; 'degraded' means the cache is being bypassed."""
    await services.embedder.keep_alive()
    try:
        redis_ok = bool(await services.redis.ping())
    except (RedisError, OSError):
        redis_ok = False
    embedder_ok = services.embedder.is_ready
    return HealthResponse(
        status="ok" if (redis_ok and embedder_ok) else "degraded",
        redis="up" if redis_ok else "down",
        embedder="up" if embedder_ok else "down",
        circuit_breaker_state=services.router.breaker.state,
    )


@router.get("/v1/admin/stats", response_model=AdminStatsResponse)
async def admin_stats(services: ServicesDep, _: AdminAuthDep) -> AdminStatsResponse:
    breaker = services.router.breaker
    s = services.settings
    return AdminStatsResponse(
        **services.stats.model_dump(),
        circuit_breaker_state=breaker.state,
        consecutive_cloud_failures=breaker.failure_count,
        fast_tier_status=services.router.fast_tier_status,
        local_model=s.local_model,
        cloud_model=s.cloud_model,
        allow_outage_simulation=s.allow_outage_simulation,
        allow_model_override=s.allow_model_override,
        complexity_threshold=s.complexity_threshold,
        similarity_threshold=s.similarity_threshold,
    )


@router.get("/v1/admin/recent", response_model=list[RecentRequest])
async def admin_recent(services: ServicesDep, _: AdminAuthDep) -> list[RecentRequest]:
    """Return up to 30 most recent request traces, newest first."""
    return services.stats.recent_requests()


@router.get("/metrics")
async def metrics(services: ServicesDep, _: AdminAuthDep) -> Response:
    """Expose Prometheus text-format metrics for scraping."""
    set_breaker_state(services.router.breaker.state)
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)
