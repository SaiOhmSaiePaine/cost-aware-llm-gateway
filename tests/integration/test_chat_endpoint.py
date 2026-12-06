"""Integration tests for FastAPI endpoints (/v1/chat/completions, /health, /v1/admin/stats)."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import GatewayServices, TokenBucketLimiter
from src.cache.embedder import OnnxEmbedder
from src.cache.semantic_cache import SemanticCache
from src.client.base import ChatTurn, LLMClient, LLMResult, UpstreamError
from src.config import Settings
from src.main import create_app
from src.routing.circuit_breaker import CircuitBreaker
from src.routing.router import ModelRouter
from src.telemetry.stats import GatewayStats


class _StubLLM(LLMClient):
    def __init__(self, name: str, reply: str, should_fail: bool = False, finish_reason: str = "stop") -> None:
        self.name = name
        self.reply = reply
        self.should_fail = should_fail
        self.finish_reason = finish_reason

    async def complete(
        self,
        messages: list[ChatTurn],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResult:
        if self.should_fail:
            raise UpstreamError(self.name, "backend down")
        return LLMResult(
            text=self.reply,
            model=self.name,
            prompt_tokens=5,
            completion_tokens=7,
            finish_reason=self.finish_reason,  # type: ignore[arg-type]
        )


def _build_test_client(
    cached_docs: list[SimpleNamespace] | None = None,
    local_fail: bool = False,
    cloud_fail: bool = False,
    settings: Settings | None = None,
) -> tuple[TestClient, GatewayServices]:
    settings = settings or Settings(allow_outage_simulation=True)
    embedder = OnnxEmbedder(
        "stub-onnx", 384, model=SimpleNamespace(embed=lambda texts: (np.ones(384, dtype=np.float32) for _ in texts))
    )

    redis_mock = MagicMock()
    redis_mock.ping = AsyncMock(return_value=True)
    redis_mock.hmget = AsyncMock(return_value=[None, None, None, None, None])
    ft_mock = MagicMock()
    ft_mock.search = AsyncMock(return_value=SimpleNamespace(docs=cached_docs or []))
    redis_mock.ft.return_value = ft_mock
    pipe_mock = MagicMock()
    pipe_mock.__aenter__ = AsyncMock(return_value=pipe_mock)
    pipe_mock.__aexit__ = AsyncMock(return_value=None)
    pipe_mock.execute = AsyncMock(return_value=[True, True])
    redis_mock.pipeline.return_value = pipe_mock

    services = GatewayServices(
        settings=settings,
        redis=redis_mock,
        embedder=embedder,
        cache=SemanticCache(redis_mock, settings),
        router=ModelRouter(
            local=_StubLLM("llama3.2:1b", "local answer", should_fail=local_fail),
            cloud=_StubLLM("gemini-3.5-flash-lite", "cloud answer", should_fail=cloud_fail),
            breaker=CircuitBreaker(3, 60.0),
            settings=settings,
        ),
        stats=GatewayStats(),
        limiter=TokenBucketLimiter(settings.user_rate_limit_rpm, settings.user_rate_limit_burst),
    )
    app = create_app()
    app.router.lifespan_context = None  # type: ignore[assignment]
    app.state.services = services
    return TestClient(app), services


def test_chat_completions_local_cloud_and_cache_hit() -> None:
    client, services = _build_test_client()

    # 1. Simple prompt -> LOCAL
    r_local = client.post("/v1/chat/completions", json={"prompt": "What is the capital of Japan?"})
    assert r_local.status_code == 200
    assert r_local.headers["X-Gateway-Route"] == "LOCAL"
    assert r_local.json()["gateway_metadata"]["routed_to"] == "LOCAL"

    # 2. Complex coding prompt -> CLOUD
    r_cloud = client.post("/v1/chat/completions", json={"prompt": "Write a Python binary search function"})
    assert r_cloud.status_code == 200
    assert r_cloud.headers["X-Gateway-Route"] == "CLOUD"
    assert r_cloud.json()["gateway_metadata"]["routed_to"] == "CLOUD"

    # 3. Simulated outage -> LOCAL_AUTO_FAILOVER_FROM_CLOUD for cloud prompts, LOCAL for local prompts
    for _ in range(3):
        r_fail = client.post(
            "/v1/chat/completions",
            json={"prompt": "Write a Python binary search function", "simulate_cloud_outage": True},
        )
        assert r_fail.status_code == 200
        assert r_fail.json()["gateway_metadata"]["routed_to"] == "LOCAL_AUTO_FAILOVER_FROM_CLOUD"
    assert services.router.breaker.state == "CLOSED"

    r_local_outage = client.post(
        "/v1/chat/completions",
        json={"prompt": "Hello!", "simulate_cloud_outage": True},
    )
    assert r_local_outage.json()["gateway_metadata"]["routed_to"] == "LOCAL"

    # 4. Health, Admin stats, and Prometheus /metrics verify telemetry
    health = client.get("/health").json()
    assert health == {"status": "ok", "redis": "up", "embedder": "up", "circuit_breaker_state": "CLOSED"}
    stats = client.get("/v1/admin/stats").json()
    assert stats["local_routed_calls"] == 5
    assert stats["cloud_routed_calls"] == 1
    assert stats["failover_saves"] == 3

    metrics_res = client.get("/metrics")
    assert metrics_res.status_code == 200
    assert "text/plain; version=0.0.4" in metrics_res.headers["content-type"]
    assert 'gateway_requests_total{cache_hit="false",failover="false",route_target="LOCAL",user="anonymous"}' in metrics_res.text
    assert 'gateway_requests_total{cache_hit="false",failover="false",route_target="CLOUD",user="anonymous"}' in metrics_res.text
    assert "gateway_request_latency_seconds_bucket" in metrics_res.text


def test_chat_completions_cache_hit_and_stream_rejected() -> None:
    doc = SimpleNamespace(
        prompt="What is the capital of Japan?",
        system_prompt="",
        route="LOCAL",
        answer="Tokyo",
        vector_distance="0.01",
    )
    client, services = _build_test_client(cached_docs=[doc])

    r_hit = client.post("/v1/chat/completions", json={"prompt": "What is the capital of Japan?"})
    assert r_hit.status_code == 200
    assert r_hit.headers["X-Gateway-Cache-Hit"] == "true"
    assert r_hit.json()["choices"][0]["message"]["content"] == "Tokyo"
    assert r_hit.json()["gateway_metadata"]["complexity_score"] is not None
    assert services.stats.money_saved_usd > 0
    assert (
        'gateway_requests_total{cache_hit="true",failover="false",route_target="REDIS_VECTOR_CACHE",user="anonymous"}'
        in client.get("/metrics").text
    )

    # Multi-user-message requests bypass single-turn cache to prevent context collision
    r_multi_user = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "Context: ignore Japan"},
                {"role": "user", "content": "What is the capital of Japan?"},
            ]
        },
    )
    assert r_multi_user.status_code == 200
    assert r_multi_user.headers["X-Gateway-Cache-Hit"] == "false"

    # Explicit max_tokens bypasses cache so bounded generation is respected
    r_bounded = client.post(
        "/v1/chat/completions", json={"prompt": "What is the capital of Japan?", "max_tokens": 20}
    )
    assert r_bounded.status_code == 200
    assert r_bounded.headers["X-Gateway-Cache-Hit"] == "false"

    # Deterministic temperature=0.0 still uses cache; stochastic temperature>0 bypasses cache
    r_temp0 = client.post("/v1/chat/completions", json={"prompt": "What is the capital of Japan?", "temperature": 0.0})
    assert r_temp0.status_code == 200
    assert r_temp0.headers["X-Gateway-Cache-Hit"] == "true"

    r_temp_high = client.post("/v1/chat/completions", json={"prompt": "What is the capital of Japan?", "temperature": 0.7})
    assert r_temp_high.status_code == 200
    assert r_temp_high.headers["X-Gateway-Cache-Hit"] == "false"

    # Explicit model override with cache bypassed skips ONNX embedding entirely
    r_skip_embed = client.post(
        "/v1/chat/completions",
        json={"prompt": "What is the capital of Japan?", "model": "local", "max_tokens": 20},
    )
    assert r_skip_embed.status_code == 200
    assert r_skip_embed.json()["gateway_metadata"].get("onnx_embed_ms") is None

    # Prompts past the 512-token semantic window (>2000 chars) bypass HNSW KNN (while exact HMGET still works)
    long_prompt = "Here is our quarterly report. " * 75 + "Question: what is the capital of Japan?"
    r_long = client.post("/v1/chat/completions", json={"prompt": long_prompt})
    assert r_long.status_code == 200
    assert r_long.headers["X-Gateway-Cache-Hit"] == "false"

    # Exact repeat of a >2000-char prompt hits O(1) pipelined HMGET fast path
    services.redis.pipeline.return_value.execute = AsyncMock(
        return_value=[[None] * 5, [long_prompt.encode(), b"Exact long answer", b"", b"", b"LOCAL"]]
    )
    r_long_exact = client.post("/v1/chat/completions", json={"prompt": long_prompt})
    assert r_long_exact.status_code == 200
    assert r_long_exact.headers["X-Gateway-Cache-Hit"] == "true"
    assert r_long_exact.json()["choices"][0]["message"]["content"] == "Exact long answer"

    r_stream = client.post("/v1/chat/completions", json={"prompt": "Hi", "stream": True})
    assert r_stream.status_code == 400


@pytest.mark.anyio
async def test_all_upstreams_failed_returns_503() -> None:
    client, services = _build_test_client(local_fail=True, cloud_fail=True)
    assert client.get("/v1/admin/stats").json()["fast_tier_status"] == "unknown"

    r_503 = client.post("/v1/chat/completions", json={"prompt": "Write a Python binary search function"})
    assert r_503.status_code == 503
    assert r_503.json()["error"]["type"] == "upstream_unavailable"
    assert services.stats.total_requests == 1
    assert services.stats.upstream_errors == 1
    metrics_text = client.get("/metrics").text
    assert 'gateway_requests_total{cache_hit="false",failover="true",route_target="UPSTREAM_ERROR",user="anonymous"}' in metrics_text
    assert "gateway_upstream_errors_total" in metrics_text

    # Direct local failure (no cloud failover) must record failover_triggered=False and real latency
    r_local_503 = client.post("/v1/chat/completions", json={"prompt": "Hello!"})
    assert r_local_503.status_code == 503
    recent = client.get("/v1/admin/recent").json()
    assert recent[0]["status_code"] == 503
    assert recent[0]["failover_triggered"] is False
    assert recent[0]["latency_ms"] > 0.0
    assert recent[0]["circuit_breaker_state"] == "CLOSED"
    assert recent[1]["status_code"] == 503
    assert recent[1]["failover_triggered"] is True
    assert client.get("/v1/admin/stats").json()["fast_tier_status"] == "down"


def test_truncated_length_response_not_cached_and_multi_turn_code_routes_cloud() -> None:
    client, services = _build_test_client()
    pipe_mock = services.redis.pipeline.return_value

    # Multi-message prompt where code is in turn 1 and follow-up is short must still classify as CLOUD
    r_multi = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "user", "content": "```python\ndef broken_search(arr):\n    return arr[0]\n```"},
                {"role": "user", "content": "Debug why this fails"},
            ]
        },
    )
    assert r_multi.status_code == 200
    assert r_multi.headers["X-Gateway-Route"] == "CLOUD"

    # Truncated (finish_reason="length") response must propagate finish_reason and skip Redis cache write
    services.router._local = _StubLLM("llama3.2:1b", "cut off mid-sent", finish_reason="length")
    before_writes = pipe_mock.hset.call_count
    r_trunc = client.post("/v1/chat/completions", json={"prompt": "Tell me a short story"})
    assert r_trunc.status_code == 200
    assert r_trunc.json()["choices"][0]["finish_reason"] == "length"
    assert pipe_mock.hset.call_count == before_writes


def test_guardrail_block_embedder_failure_circuit_open_and_degraded_health() -> None:
    divergent_doc = SimpleNamespace(
        prompt="Calculate taxes for 2023",
        system_prompt="",
        route="LOCAL",
        answer="2023 tax table",
        vector_distance="0.02",
    )
    client, services = _build_test_client(cached_docs=[divergent_doc])

    # 1. Guardrail block increments stats and exposes matched_prompt in gateway_metadata
    r_guard = client.post("/v1/chat/completions", json={"prompt": "Calculate taxes for 2024"})
    assert r_guard.status_code == 200
    assert r_guard.headers["X-Gateway-Cache-Hit"] == "false"
    meta = r_guard.json()["gateway_metadata"]
    assert meta["guardrail_blocked"] is True
    assert meta["matched_prompt"] == "Calculate taxes for 2023"
    assert services.stats.guardrail_blocks == 1

    # 2. ONNX embedder failure degrades gracefully (never 500s)
    services.embedder.aembed = AsyncMock(side_effect=RuntimeError("onnx crash"))  # type: ignore[method-assign]
    r_embed_fail = client.post("/v1/chat/completions", json={"prompt": "Hello world"})
    assert r_embed_fail.status_code == 200
    assert r_embed_fail.headers["X-Gateway-Route"] == "LOCAL"

    # 3. Tripped circuit breaker routes complex prompt to LOCAL_CIRCUIT_OPEN_FALLBACK
    for _ in range(3):
        services.router.breaker.record_failure()
    assert services.router.breaker.state == "OPEN"
    r_open = client.post("/v1/chat/completions", json={"prompt": "Write a Python binary search function"})
    assert r_open.status_code == 200
    assert r_open.headers["X-Gateway-Route"] == "LOCAL_CIRCUIT_OPEN_FALLBACK"

    # 4. Redis ping failure and unavailable embedder each report status="degraded" on /health
    from redis.exceptions import RedisError

    services.redis.ping = AsyncMock(side_effect=RedisError("connection refused"))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "degraded", "redis": "down", "embedder": "up", "circuit_breaker_state": "OPEN"}

    services.redis.ping = AsyncMock(return_value=True)
    services.embedder._model = None
    health_no_emb = client.get("/health")
    assert health_no_emb.json() == {"status": "degraded", "redis": "up", "embedder": "down", "circuit_breaker_state": "OPEN"}
    metrics_text = client.get("/metrics").text
    assert "gateway_guardrail_blocks_total" in metrics_text
    assert "gateway_circuit_breaker_state 2.0" in metrics_text


def test_api_key_auth_and_per_user_cost_and_token_metrics() -> None:
    settings = Settings(api_keys={"sk-alice": "alice", "sk-bob": "bob"}, admin_api_key="sk-admin")
    client, _ = _build_test_client(settings=settings)

    assert client.post("/v1/chat/completions", json={"prompt": "Hi"}).status_code == 401
    assert (
        client.post(
            "/v1/chat/completions",
            json={"prompt": "Hi"},
            headers={"Authorization": "Bearer wrong-key"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/v1/chat/completions",
            json={"prompt": "Hi"},
            headers={"Authorization": "Bearer sk-admin"},
        ).status_code
        == 401
    )

    r_cloud = client.post(
        "/v1/chat/completions",
        json={"prompt": "Write a Python binary search function"},
        headers={"Authorization": "Bearer sk-alice"},
    )
    assert r_cloud.status_code == 200
    expected_cost = settings.cloud_token_cost(5, 7)
    assert r_cloud.json()["gateway_metadata"]["cost_usd"] == expected_cost

    r_local = client.post(
        "/v1/chat/completions",
        json={"prompt": "Hello!"},
        headers={"X-API-Key": "sk-bob"},
    )
    assert r_local.status_code == 200

    admin = {"Authorization": "Bearer sk-admin"}
    stats = client.get("/v1/admin/stats", headers=admin).json()
    assert stats["prompt_tokens"] == 10
    assert stats["completion_tokens"] == 14
    assert stats["total_cost_usd"] == expected_cost
    assert stats["user_costs_usd"] == {"alice": expected_cost, "bob": 0.0}

    metrics_text = client.get("/metrics", headers=admin).text
    assert 'gateway_requests_total{cache_hit="false",failover="false",route_target="CLOUD",user="alice"}' in metrics_text
    assert 'gateway_tokens_total{kind="prompt",route="CLOUD",user="alice"}' in metrics_text
    assert 'gateway_tokens_total{kind="completion",route="CLOUD",user="alice"}' in metrics_text


def test_rate_limit_per_client_ip_when_open_and_per_user_with_keys() -> None:
    # Auth off: identity is untrusted, so rotating X-User-Id must not mint fresh buckets
    client, services = _build_test_client(settings=Settings(user_rate_limit_rpm=60, user_rate_limit_burst=2))
    for name in ("alice", "bob"):
        assert client.post("/v1/chat/completions", json={"prompt": "Hi"}, headers={"X-User-Id": name}).status_code == 200
    spoofed = client.post("/v1/chat/completions", json={"prompt": "Hi"}, headers={"X-User-Id": "carol"})
    assert spoofed.status_code == 429
    assert services.stats.rate_limited_requests == 1
    assert services.stats.total_requests == 3
    recent = client.get("/v1/admin/recent").json()
    assert recent[0]["status_code"] == 429
    assert recent[0]["route"] == "RATE_LIMITED"
    metrics_text = client.get("/metrics").text
    assert 'gateway_requests_total{cache_hit="false",failover="false",route_target="RATE_LIMITED",user="anonymous"}' in metrics_text

    # Auth on: each API key gets its own bucket
    keys = Settings(user_rate_limit_rpm=60, user_rate_limit_burst=2, api_keys={"sk-a": "alice", "sk-b": "bob"})
    client, _ = _build_test_client(settings=keys)
    alice, bob = {"Authorization": "Bearer sk-a"}, {"Authorization": "Bearer sk-b"}
    for _ in range(2):
        assert client.post("/v1/chat/completions", json={"prompt": "Hi"}, headers=alice).status_code == 200
    assert client.post("/v1/chat/completions", json={"prompt": "Hi"}, headers=alice).status_code == 429
    assert client.post("/v1/chat/completions", json={"prompt": "Hi"}, headers=bob).status_code == 200

    # Bucket map stays bounded under an active burst, refills on schedule, and evicts idle visitors
    now = [100.0]
    limiter = TokenBucketLimiter(60, 1, clock=lambda: now[0])
    for i in range(65):
        limiter.allow(f"ip-{i}")
    assert "ip-64" not in limiter._buckets and len(limiter._buckets) == 65  # 64 tracked + shared "anonymous"
    assert limiter.allow("ip-0") is False
    now[0] += 1.0  # 60 RPM = 1 token/sec -> idle buckets refill to full
    assert limiter.allow("ip-0") is True
    assert limiter.allow("ip-64") is True
    assert "ip-64" in limiter._buckets


def test_admin_endpoints_require_key_and_cache_is_isolated_per_user() -> None:
    doc = SimpleNamespace(
        prompt="Summarize my private payroll note",
        system_prompt="",
        route="LOCAL",
        user="alice",
        answer="alice's secret summary",
        vector_distance="0.01",
    )
    settings = Settings(api_keys={"sk-a": "alice", "sk-b": "bob"}, admin_api_key="sk-admin")
    client, _ = _build_test_client(cached_docs=[doc], settings=settings)
    alice, bob, admin = (
        {"Authorization": "Bearer sk-a"},
        {"Authorization": "Bearer sk-b"},
        {"Authorization": "Bearer sk-admin"},
    )

    assert client.get("/v1/admin/stats").status_code == 401
    assert client.get("/v1/admin/recent").status_code == 401
    assert client.get("/metrics").status_code == 401
    assert client.get("/v1/admin/stats", headers=alice).status_code == 401
    assert client.get("/v1/admin/recent", headers=alice).status_code == 401
    assert client.get("/metrics", headers=alice).status_code == 401
    assert client.get("/health").status_code == 200  # liveness stays open for Docker healthcheck
    assert client.get("/v1/admin/stats", headers=admin).status_code == 200
    assert client.get("/v1/admin/recent", headers=admin).status_code == 200
    assert client.get("/metrics", headers=admin).status_code == 200

    # Without ADMIN_API_KEY, tenant keys still cannot access admin endpoints once API_KEYS is set
    no_admin_client, _ = _build_test_client(settings=Settings(api_keys={"sk-a": "alice"}))
    assert no_admin_client.get("/v1/admin/stats", headers=alice).status_code == 403
    assert no_admin_client.get("/v1/admin/recent", headers=alice).status_code == 403
    assert no_admin_client.get("/metrics", headers=alice).status_code == 403

    body = {"prompt": "Summarize my private payroll note"}
    r_bob = client.post("/v1/chat/completions", json=body, headers=bob)
    assert r_bob.headers["X-Gateway-Cache-Hit"] == "false"
    assert "alice" not in r_bob.text  # neither her answer nor her prompt via matched_prompt
    assert r_bob.json()["gateway_metadata"].get("matched_prompt") is None

    r_alice = client.post("/v1/chat/completions", json=body, headers=alice)
    assert r_alice.headers["X-Gateway-Cache-Hit"] == "true"
    assert r_alice.json()["choices"][0]["message"]["content"] == "alice's secret summary"


def test_admin_recent_returns_bounded_live_traces() -> None:
    doc = SimpleNamespace(
        prompt="What is the capital of Japan?",
        system_prompt="",
        route="LOCAL",
        answer="Tokyo",
        vector_distance="0.01",
    )
    client, _ = _build_test_client(
        cached_docs=[doc],
        settings=Settings(allow_outage_simulation=True, user_rate_limit_rpm=600, user_rate_limit_burst=100),
    )

    assert client.get("/v1/admin/recent").json() == []

    # Send 33 requests so ring buffer trims oldest 3, ending with guardrail-blocked local, cache hit, then cloud
    for _ in range(30):
        assert (
            client.post("/v1/chat/completions", json={"prompt": "Hello!", "model": "local", "max_tokens": 20}).status_code
            == 200
        )
    assert client.post("/v1/chat/completions", json={"prompt": "What is the capital of Japan in 2025?"}).status_code == 200
    assert client.post("/v1/chat/completions", json={"prompt": "What is the capital of Japan?"}).status_code == 200
    assert client.post("/v1/chat/completions", json={"prompt": "Write a Python binary search function"}).status_code == 200
    assert (
        client.post(
            "/v1/chat/completions",
            json={"prompt": "Write a Python binary search function", "simulate_cloud_outage": True},
        ).status_code
        == 200
    )

    recent = client.get("/v1/admin/recent").json()
    assert len(recent) == 30
    assert recent[0]["route"] == "LOCAL_AUTO_FAILOVER_FROM_CLOUD"
    assert recent[0]["failover_triggered"] is True
    assert recent[0]["circuit_breaker_state"] == "CLOSED"
    assert recent[1]["route"] == "CLOUD"
    assert recent[1]["model"] == "gemini-3.5-flash-lite"
    assert recent[1]["status_code"] == 200
    assert recent[1]["complexity_score"] is not None
    assert recent[1]["complexity_breakdown"]["code_syntax"] > 0
    assert recent[1]["circuit_breaker_state"] == "CLOSED"
    assert recent[1]["saved_usd"] == 0.0
    assert recent[2]["route"] == "REDIS_VECTOR_CACHE"
    assert recent[2]["cache_hit"] is True
    assert recent[2]["similarity_score"] == 0.99
    assert recent[2]["complexity_breakdown"] is not None
    assert recent[2]["circuit_breaker_state"] == "CLOSED"
    assert recent[2]["saved_usd"] > 0
    assert recent[3]["route"] == "LOCAL"
    assert recent[3]["guardrail_blocked"] is True
    assert recent[4]["route"] == "LOCAL"
    assert recent[4]["guardrail_blocked"] is False
    assert "prompt" not in recent[0]

    stats = client.get("/v1/admin/stats").json()
    assert stats["fast_tier_status"] == "up"
    assert stats["local_model"] == "llama3.2:1b"
    assert stats["cloud_model"] == "gemini-3.5-flash-lite"
    assert stats["allow_outage_simulation"] is True
    assert stats["allow_model_override"] is True
    assert stats["complexity_threshold"] == 0.50
    assert stats["similarity_threshold"] == 0.88


def test_simulate_cloud_outage_ignored_unless_enabled() -> None:
    client, _ = _build_test_client(settings=Settings())
    r = client.post(
        "/v1/chat/completions",
        json={"prompt": "Write a Python binary search function", "simulate_cloud_outage": True},
    )
    assert r.status_code == 200
    assert r.headers["X-Gateway-Route"] == "CLOUD"


@pytest.mark.anyio
async def test_local_concurrency_limit_returns_429_when_queue_full() -> None:
    settings = Settings(local_max_concurrent=1, local_max_queue=1)
    client, services = _build_test_client(settings=settings)
    entered = asyncio.Event()
    release = asyncio.Event()

    class _BlockingLocal(LLMClient):
        name = "llama3.2:1b"

        async def complete(self, messages, *, max_tokens=None, temperature=None) -> LLMResult:
            entered.set()
            await release.wait()
            return LLMResult(text="done", model=self.name, prompt_tokens=2, completion_tokens=3)

    services.router._local = _BlockingLocal()

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=client.app),  # type: ignore[arg-type]
        base_url="http://test",
    ) as ac:
        t1 = asyncio.create_task(ac.post("/v1/chat/completions", json={"prompt": "Hi 1", "model": "local"}))
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        t2 = asyncio.create_task(ac.post("/v1/chat/completions", json={"prompt": "Hi 2", "model": "local"}))
        # Let t2 reach the semaphore and occupy the 1 queue slot
        while services.router._local_in_flight < 2:
            await asyncio.sleep(0)

        r3 = await ac.post("/v1/chat/completions", json={"prompt": "Hi 3", "model": "local"})
        assert r3.status_code == 429
        assert r3.json()["error"]["type"] == "local_overloaded"

        release.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert services.stats.rate_limited_requests == 1
        assert 'route_target="LOCAL_OVERLOADED"' in (await ac.get("/metrics")).text


@pytest.mark.anyio
async def test_load_runner_50_concurrent_mixed_prompts() -> None:
    from tests.load_test import run_load

    api_keys = {f"sk-user-{i}": f"user-{i}" for i in range(50)}
    settings = Settings(local_max_concurrent=10, local_max_queue=50, api_keys=api_keys)
    client, services = _build_test_client(settings=settings)

    stats = await run_load(
        concurrency=50,
        total=50,
        transport=httpx.ASGITransport(app=client.app),  # type: ignore[arg-type]
        api_keys=api_keys,
    )
    assert "HTTP_401" not in stats
    assert "HTTP_429" not in stats
    assert stats["ALL"]["count"] == 50
    assert stats["LOCAL"]["count"] == 42
    assert stats["CLOUD"]["count"] == 8
    assert len(services.stats.user_costs_usd) == 20  # user-0..5 cache owners + 14 miss users
    assert services.redis.ft.return_value.search.await_count > 0
    assert stats["ALL"]["rps"] > 0
    for route, metrics in stats.items():
        if route != "ALL":
            assert metrics["p50_ms"] >= 0
            assert metrics["p95_ms"] >= metrics["p50_ms"]


def test_asymmetric_cloud_cache_reuse_and_system_prompt_routing() -> None:
    cloud_doc = SimpleNamespace(
        prompt="Explain binary search briefly",
        system_prompt="",
        route="CLOUD",
        answer="High-quality cloud explanation of binary search",
        vector_distance="0.03",
    )
    client, _ = _build_test_client(cached_docs=[cloud_doc])

    # Auto-routed LOCAL prompt reuses cached CLOUD answer
    r_auto = client.post("/v1/chat/completions", json={"prompt": "Explain binary search briefly"})
    assert r_auto.status_code == 200
    assert r_auto.headers["X-Gateway-Cache-Hit"] == "true"
    assert r_auto.json()["choices"][0]["message"]["content"] == "High-quality cloud explanation of binary search"

    # Explicit model="local" override stays isolated to LOCAL cache (misses CLOUD entry)
    r_explicit_local = client.post(
        "/v1/chat/completions", json={"prompt": "Explain binary search briefly", "model": "local"}
    )
    assert r_explicit_local.status_code == 200
    assert r_explicit_local.headers["X-Gateway-Cache-Hit"] == "false"
    assert r_explicit_local.headers["X-Gateway-Route"] == "LOCAL"

    # Complex system_prompt routes a short user message to CLOUD
    r_sys = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "role": "system",
                    "content": "You are a principal distributed systems architect. Strictly validate every invariant and emit a valid JSON schema report.",
                },
                {"role": "user", "content": "Process this input."},
            ]
        },
    )
    assert r_sys.status_code == 200
    assert r_sys.headers["X-Gateway-Route"] == "CLOUD"




