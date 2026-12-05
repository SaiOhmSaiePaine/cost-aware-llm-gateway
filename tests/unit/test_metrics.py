"""Unit tests for Prometheus metrics and unified GatewayStats recorder."""
from prometheus_client.exposition import CONTENT_TYPE_PLAIN_0_0_4

from src.config import Settings
from src.routing.router import RouteTarget
from src.telemetry.metrics import render_metrics, set_breaker_state
from src.telemetry.stats import GatewayStats


def test_unified_stats_and_prometheus_exposition() -> None:
    stats = GatewayStats()
    stats.record_embed(1.8)
    stats.record_guardrail_block()
    stats.record_cache_hit(RouteTarget.CACHE, latency_ms=2.4, saved_usd=0.005, breaker_state="CLOSED")
    stats.record_dispatch(
        RouteTarget.LOCAL,
        latency_ms=18.0,
        saved_usd=0.005,
        breaker_state="CLOSED",
        user="alice",
    )
    stats.record_dispatch(
        RouteTarget.LOCAL_FAILOVER,
        latency_ms=42.0,
        saved_usd=0.005,
        breaker_state="OPEN",
        failover=True,
        prompt_tokens=10,
        completion_tokens=20,
        cost_usd=0.0,
        user="alice",
    )
    stats.record_dispatch(
        RouteTarget.CLOUD,
        latency_ms=120.0,
        saved_usd=0.0,
        breaker_state="CLOSED",
        prompt_tokens=100,
        completion_tokens=200,
        cost_usd=0.00035,
        user="alice",
    )
    stats.record_upstream_error(breaker_state="HALF_OPEN")

    assert stats.total_requests == 5
    assert stats.cache_hits == 1
    assert stats.guardrail_blocks == 1
    assert stats.local_routed_calls == 2
    assert stats.cloud_routed_calls == 1
    assert stats.failover_saves == 1
    assert stats.upstream_errors == 1
    assert stats.prompt_tokens == 110
    assert stats.completion_tokens == 220
    assert stats.total_cost_usd == 0.00035
    assert stats.user_costs_usd == {"alice": 0.00035}
    assert stats.money_saved_usd == 0.015
    assert stats.avg_latency_ms_by_tier == {"CACHE": 2.4, "LOCAL": 18.0, "FAILOVER": 42.0, "CLOUD": 120.0}
    assert "_latency_totals" not in stats.model_dump()

    payload, content_type = render_metrics()
    text = payload.decode("utf-8")
    assert content_type == CONTENT_TYPE_PLAIN_0_0_4
    assert (
        'gateway_requests_total{cache_hit="true",failover="false",route_target="REDIS_VECTOR_CACHE",user="anonymous"}'
        in text
    )
    assert (
        'gateway_requests_total{cache_hit="false",failover="true",route_target="LOCAL_AUTO_FAILOVER_FROM_CLOUD",user="alice"}'
        in text
    )
    assert (
        'gateway_requests_total{cache_hit="false",failover="true",route_target="UPSTREAM_ERROR",user="anonymous"}'
        in text
    )
    assert 'gateway_tokens_total{kind="prompt",route="CLOUD",user="alice"}' in text
    assert 'gateway_tokens_total{kind="completion",route="CLOUD",user="alice"}' in text
    assert 'gateway_request_latency_seconds_bucket{le="0.005",route_target="REDIS_VECTOR_CACHE"}' in text
    assert "gateway_onnx_embed_latency_seconds_count" in text
    assert "gateway_guardrail_blocks_total" in text
    assert "gateway_upstream_errors_total" in text
    assert "gateway_cost_saved_usd_total" in text
    assert "gateway_circuit_breaker_state 1.0" in text

    set_breaker_state("CLOSED")
    assert "gateway_circuit_breaker_state 0.0" in render_metrics()[0].decode("utf-8")


def test_token_cost_calculation_with_zero_token_fallback() -> None:
    s = Settings()
    assert s.cloud_token_cost(0, 0) == s.cloud_cost_per_request_usd
    assert s.local_token_cost(0, 0) == s.local_cost_per_request_usd
    assert s.cloud_token_cost(1000, 2000) == round(
        s.cloud_input_cost_per_1k_tokens_usd + 2 * s.cloud_output_cost_per_1k_tokens_usd, 6
    )


def test_recent_ring_buffer_bounded_to_30_newest_first() -> None:
    stats = GatewayStats()
    for i in range(35):
        stats.record_dispatch(
            RouteTarget.LOCAL,
            latency_ms=float(i),
            saved_usd=0.001,
            breaker_state="CLOSED",
            model=f"model-{i}",
            complexity_score=0.1,
        )

    recent = stats.recent_requests()
    assert len(recent) == 30
    assert recent[0].model == "model-34"
    assert recent[-1].model == "model-5"
    assert "_recent" not in stats.model_dump()
