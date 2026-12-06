"""Unit tests for Phase 2.5: KNN 3 semantic cache, system isolation, LRU embed cache, model override, and bounded generation."""
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.api.schemas import ChatCompletionRequest
from src.cache.embedder import OnnxEmbedder, slice_for_embed
from src.cache.semantic_cache import SemanticCache
from src.client.base import ChatTurn, LLMClient, LLMResult
from src.config import Settings
from src.routing.circuit_breaker import CircuitBreaker
from src.routing.classifier import RouteTier
from src.routing.router import ModelRouter


class _DummyLLM(LLMClient):
    def __init__(self, name: str) -> None:
        self.name = name
        self.last_kwargs: dict[str, int | float | None] = {}

    async def complete(
        self,
        messages: list[ChatTurn],
        *,
        max_tokens: int | None = 512,
        temperature: float | None = None,
    ) -> LLMResult:
        self.last_kwargs = {"max_tokens": max_tokens, "temperature": temperature}
        return LLMResult(text="ok", model=self.name)


def _make_fake_embedder() -> OnnxEmbedder:
    call_count = 0

    def _fake_embed_list(texts: list[str]):
        nonlocal call_count
        call_count += 1
        time.sleep(0.01)  # simulate 10ms cold ONNX inference
        for _ in texts:
            yield np.ones(384, dtype=np.float32)

    embedder = OnnxEmbedder("fake-onnx", 384, model=SimpleNamespace(embed=_fake_embed_list))
    embedder.call_count = lambda: call_count  # type: ignore[attr-defined]
    return embedder


@pytest.mark.anyio
async def test_lru_embedding_cache_sub_1ms_on_repeat() -> None:
    import asyncio

    embedder = _make_fake_embedder()
    results = await asyncio.gather(*(embedder.aembed("What is the capital of Japan?") for _ in range(5)))
    t0 = time.perf_counter()
    vec2 = await embedder.aembed("  what is the CAPITAL of japan?  ")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert all(v == vec2 for v in results)
    assert elapsed_ms <= 1.0
    assert embedder.call_count() == 1  # type: ignore[attr-defined]


@pytest.mark.anyio
async def test_aembed_updates_lru_recency_and_evicts_least_recently_used(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.cache.embedder as embedder_mod

    monkeypatch.setattr(embedder_mod, "_LRU_MAXSIZE", 3)
    embedder = _make_fake_embedder()

    await embedder.aembed("k1")
    await embedder.aembed("k2")
    await embedder.aembed("k3")
    assert embedder.call_count() == 3  # type: ignore[attr-defined]

    # Touch "k1" via aembed hit so "k2" becomes the least-recently-used entry
    await embedder.aembed("k1")
    await embedder.aembed("k4")  # evicts "k2", keeps "k1", "k3", "k4"
    assert embedder.call_count() == 4  # type: ignore[attr-defined]

    await embedder.aembed("k1")  # must still be cached in memory
    assert embedder.call_count() == 4  # type: ignore[attr-defined]
    await embedder.aembed("k2")  # was evicted, so this re-runs cold embed
    assert embedder.call_count() == 5  # type: ignore[attr-defined]


def _make_redis_mock(docs: list[SimpleNamespace] | None = None, hmget_val: list[object] | None = None) -> tuple[MagicMock, MagicMock]:
    ft_mock = MagicMock()
    ft_mock.search = AsyncMock(return_value=SimpleNamespace(docs=docs or []))
    pipe_mock = MagicMock()
    pipe_mock.__aenter__ = AsyncMock(return_value=pipe_mock)
    pipe_mock.__aexit__ = AsyncMock(return_value=None)
    pipe_mock.hmget = MagicMock()
    pipe_mock.execute = AsyncMock(return_value=[])
    redis_mock = MagicMock()
    redis_mock.ft.return_value = ft_mock
    redis_mock.hmget = AsyncMock(return_value=hmget_val if hmget_val is not None else [None, None, None, None, None])
    redis_mock.pipeline.return_value = pipe_mock
    return redis_mock, ft_mock


@pytest.mark.anyio
async def test_knn3_returns_second_neighbor_when_first_blocked_by_guardrail() -> None:
    settings = Settings()
    docs = [
        SimpleNamespace(
            prompt="Calculate 15% tip on $60",
            system_prompt="",
            answer="$9.00",
            vector_distance="0.04",  # similarity 0.96, blocked by number mismatch ($60 vs $90)
        ),
        SimpleNamespace(
            prompt="What is a 15% tip on $90?",
            system_prompt="",
            answer="$13.50",
            vector_distance="0.08",  # similarity 0.92, passes guardrails!
        ),
    ]
    redis_mock, _ = _make_redis_mock(docs)

    cache = SemanticCache(redis_mock, settings)
    res = await cache.lookup("Calculate 15% tip on $90", b"\x00" * 1536)

    assert res.hit is True
    assert res.answer == "$13.50"
    assert res.matched_prompt == "What is a 15% tip on $90?"
    assert res.guardrail_blocked is False


@pytest.mark.anyio
async def test_system_prompt_isolation_prevents_cache_collision() -> None:
    settings = Settings()
    docs = [
        SimpleNamespace(
            prompt="Explain recursion",
            system_prompt="you are a pirate",
            answer="Arrr, recursion calls itself!",
            vector_distance="0.02",
        ),
        SimpleNamespace(
            prompt="Explain recursion",
            system_prompt="you are a formal professor",
            answer="Recursion is a method of self-referential definition.",
            vector_distance="0.03",
        ),
    ]
    redis_mock, _ = _make_redis_mock(docs)

    cache = SemanticCache(redis_mock, settings)
    res_prof = await cache.lookup(
        "Explain recursion", b"\x00" * 1536, system_prompt="You are a formal professor"
    )
    assert res_prof.hit is True
    assert res_prof.answer == "Recursion is a method of self-referential definition."

    res_chef = await cache.lookup(
        "Explain recursion", b"\x00" * 1536, system_prompt="You are a chef"
    )
    assert res_chef.hit is False


@pytest.mark.anyio
async def test_explicit_model_override_and_bounded_generation_forwarding() -> None:
    settings = Settings()
    local = _DummyLLM("llama3.2:1b")
    cloud = _DummyLLM("gemini-3.5-flash-lite")
    router = ModelRouter(local, cloud, CircuitBreaker(3, 60.0), settings)

    # Complex prompt forced to local via model="local"
    c_local = router.classify("Write a Python binary search function", model="local")
    assert c_local.tier is RouteTier.LOCAL_SMALL

    # Simple prompt forced to cloud via model="cloud"
    c_cloud = router.classify("Hello there", model="cloud")
    assert c_cloud.tier is RouteTier.CLOUD_FRONTIER

    # Disabled allow_model_override ignores explicit model="cloud"
    locked = ModelRouter(local, cloud, CircuitBreaker(3, 60.0), Settings(allow_model_override=False))
    assert not locked.is_explicit_override("cloud")
    assert locked.classify("Hello there", model="cloud").tier is RouteTier.LOCAL_SMALL

    # Default max_tokens=None on ChatCompletionRequest so Cloud isn't truncated, while explicit values forward
    req_default = ChatCompletionRequest.model_validate({"prompt": "Hello", "temperature": 0.2})
    assert req_default.max_tokens is None
    assert req_default.temperature == 0.2

    await router.dispatch(
        req_default.to_turns(),
        c_cloud.tier,
        max_tokens=req_default.max_tokens,
        temperature=req_default.temperature,
    )
    assert cloud.last_kwargs == {"max_tokens": None, "temperature": 0.2}

    req_bounded = ChatCompletionRequest.model_validate(
        {"prompt": "Hello", "max_tokens": 256, "temperature": 0.1}
    )
    await router.dispatch(
        req_bounded.to_turns(),
        c_local.tier,
        max_tokens=req_bounded.max_tokens,
        temperature=req_bounded.temperature,
    )
    assert local.last_kwargs == {"max_tokens": 256, "temperature": 0.1}


@pytest.mark.anyio
async def test_missing_redis_index_self_heals_on_lookup() -> None:
    from redis.exceptions import ResponseError

    settings = Settings()
    ft_mock = MagicMock()
    ft_mock.search = AsyncMock(side_effect=ResponseError("idx:llm_cache: no such index"))
    ft_mock.info = AsyncMock(side_effect=ResponseError("Unknown Index name"))
    ft_mock.create_index = AsyncMock(return_value=True)
    redis_mock = MagicMock()
    redis_mock.ft.return_value = ft_mock
    redis_mock.hmget = AsyncMock(return_value=[None, None, None, None, None])

    cache = SemanticCache(redis_mock, settings)
    res = await cache.lookup("Hello", b"\x00" * 1536)
    assert res.hit is False
    ft_mock.create_index.assert_awaited_once()


@pytest.mark.anyio
async def test_route_isolation_prevents_local_cache_from_serving_cloud_override() -> None:
    settings = Settings()
    docs = [
        SimpleNamespace(
            prompt="Hello",
            system_prompt="",
            route="LOCAL",
            answer="1B local reply",
            vector_distance="0.01",
        )
    ]
    redis_mock, _ = _make_redis_mock(docs)

    cache = SemanticCache(redis_mock, settings)
    assert (await cache.lookup("Hello", b"\x00" * 1536, route="LOCAL")).hit is True
    assert (await cache.lookup("Hello", b"\x00" * 1536, route="CLOUD")).hit is False

    # Asymmetric reuse: auto-routed LOCAL allows cached CLOUD answer; CLOUD never allows LOCAL
    docs[0].route = "CLOUD"
    hit_cloud_from_local = await cache.lookup("Hello", b"\x00" * 1536, allowed_routes=("CLOUD", "LOCAL"))
    assert hit_cloud_from_local.hit is True
    assert hit_cloud_from_local.answer == "1B local reply"

    # Legacy/untagged cache entry (route="") must not match when a specific route is requested
    docs[0].route = ""
    assert (await cache.lookup("Hello", b"\x00" * 1536, route="CLOUD")).hit is False


@pytest.mark.anyio
async def test_knn_finds_fourth_variant_past_three_guardrail_blocked_neighbors() -> None:
    settings = Settings()
    docs = [
        SimpleNamespace(prompt=f"Calculate taxes for {yr}", system_prompt="", route="LOCAL", answer=f"Tax {yr}", vector_distance="0.02")
        for yr in (2021, 2022, 2023, 2024)
    ]
    redis_mock, ft_mock = _make_redis_mock(docs)

    cache = SemanticCache(redis_mock, settings)
    res = await cache.lookup("Calculate taxes for 2024", b"\x00" * 1536, route="LOCAL")
    query_str = ft_mock.search.call_args.args[0].query_string()
    assert "KNN 10" in query_str
    for tag in ("@user_tag:", "@sys_tag:", "@route_tag:", "@model_tag:"):
        assert tag in query_str
    assert res.hit is True
    assert res.answer == "Tax 2024"


@pytest.mark.anyio
async def test_embedder_degrades_gracefully_when_model_init_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.cache.embedder as embedder_mod

    def _boom(*args, **kwargs):
        raise ValueError("HuggingFace offline")

    monkeypatch.setattr(embedder_mod, "TextEmbedding", _boom)
    embedder = OnnxEmbedder("sentence-transformers/all-MiniLM-L6-v2", 384)
    assert embedder.warmup() is None
    with pytest.raises(RuntimeError, match="unavailable"):
        await embedder.aembed("hello")


@pytest.mark.anyio
async def test_corrupted_redis_doc_missing_prompt_or_answer_is_skipped() -> None:
    settings = Settings()
    docs = [
        SimpleNamespace(route="LOCAL", vector_distance="0.01"),  # corrupted hash missing prompt & answer
        SimpleNamespace(
            prompt="What is the capital of Japan?",
            system_prompt="",
            route="LOCAL",
            answer="Tokyo",
            vector_distance="0.02",
        ),
    ]
    redis_mock, _ = _make_redis_mock(docs)

    cache = SemanticCache(redis_mock, settings)
    res = await cache.lookup("What is the capital of Japan?", b"\x00" * 1536, route="LOCAL")
    assert res.hit is True
    assert res.answer == "Tokyo"


@pytest.mark.anyio
async def test_aembed_micro_batches_concurrent_misses_and_keep_alive() -> None:
    import asyncio

    batch_sizes: list[int] = []

    def _batch_embed(texts: list[str]):
        batch_sizes.append(len(texts))
        for _ in texts:
            yield np.ones(384, dtype=np.float32)

    embedder = OnnxEmbedder("fake-onnx", 384, model=SimpleNamespace(embed=_batch_embed))
    vecs = await asyncio.gather(*(embedder.aembed(f"unique prompt {i}") for i in range(10)))
    assert len(vecs) == 10
    assert batch_sizes == [8, 2]

    # When recently used, keep_alive(60s) is a no-op; when idle threshold is 0s, it touches the model once
    await embedder.keep_alive(max_idle_seconds=60.0, block=True)
    assert batch_sizes == [8, 2]
    await embedder.keep_alive(max_idle_seconds=0.0, block=True)
    assert batch_sizes == [8, 2, 1]


@pytest.mark.anyio
async def test_aembed_batch_propagates_model_exception_to_waiters() -> None:
    import asyncio

    def _failing_embed(texts: list[str]):
        raise ValueError("onnx runtime crash")

    embedder = OnnxEmbedder("fake-onnx", 384, model=SimpleNamespace(embed=_failing_embed))
    results = await asyncio.gather(
        embedder.aembed("fail one"),
        embedder.aembed("fail two"),
        return_exceptions=True,
    )
    assert all(isinstance(r, ValueError) and "onnx runtime crash" in str(r) for r in results)


@pytest.mark.anyio
async def test_user_isolation_prevents_cross_tenant_hit_and_guardrail_prompt_leak() -> None:
    settings = Settings()
    docs = [
        SimpleNamespace(
            prompt="Payroll for 2023",
            system_prompt="",
            route="LOCAL",
            user="alice",
            answer="2023 payroll summary",
            vector_distance="0.01",
        )
    ]
    redis_mock, ft_mock = _make_redis_mock(docs)
    pipe_mock = MagicMock()
    pipe_mock.__aenter__ = AsyncMock(return_value=pipe_mock)
    pipe_mock.__aexit__ = AsyncMock(return_value=None)
    pipe_mock.execute = AsyncMock(return_value=[True, True])
    redis_mock.pipeline.return_value = pipe_mock

    cache = SemanticCache(redis_mock, settings)

    # Bob must neither hit Alice's cached answer nor see Alice's prompt via matched_prompt on guardrail mismatch
    bob_res = await cache.lookup("Payroll for 2024", b"\x00" * 1536, route="LOCAL", user="bob")
    assert bob_res.hit is False
    assert bob_res.guardrail_blocked is False
    assert bob_res.matched_prompt is None

    # Alice still hits her own entry's guardrail check and matches her own exact entry
    alice_blocked = await cache.lookup("Payroll for 2024", b"\x00" * 1536, route="LOCAL", user="alice")
    assert alice_blocked.hit is False
    assert alice_blocked.guardrail_blocked is True
    assert alice_blocked.matched_prompt == "Payroll for 2023"

    alice_hit = await cache.lookup("Payroll for 2023", b"\x00" * 1536, route="LOCAL", user="alice")
    assert alice_hit.hit is True
    assert alice_hit.answer == "2023 payroll summary"

    await cache.store("p", "a", b"\x00" * 1536, "sys", "LOCAL", "alice")
    key1 = pipe_mock.hset.call_args.args[0]
    stored = pipe_mock.hset.call_args.kwargs["mapping"]
    assert stored["user"] == "alice"
    assert f"@user_tag:{{{stored['user_tag']}}}" in ft_mock.search.call_args.args[0].query_string()

    # Deterministic keys deduplicate concurrent cold writes for identical normalized prompts, while isolating users/routes
    await cache.store("  P  ", "a2", b"\x00" * 1536, " SYS ", "LOCAL", "alice")
    assert pipe_mock.hset.call_args.args[0] == key1
    await cache.store("p", "a", b"\x00" * 1536, "sys", "LOCAL", "bob")
    assert pipe_mock.hset.call_args.args[0] != key1
    await cache.store("p", "a", b"\x00" * 1536, "sys", "CLOUD", "alice")
    assert pipe_mock.hset.call_args.args[0] != key1


@pytest.mark.anyio
async def test_ensure_vector_index_recreates_stale_index_missing_user_tag() -> None:
    from src.cache.redis_client import ensure_vector_index

    ft_mock = MagicMock()
    ft_mock.info = AsyncMock(return_value={"attributes": [[b"identifier", b"prompt"], [b"identifier", b"vector"]]})
    ft_mock.dropindex = AsyncMock(return_value=True)
    ft_mock.create_index = AsyncMock(return_value=True)
    redis_mock = MagicMock()
    redis_mock.ft.return_value = ft_mock

    assert await ensure_vector_index(redis_mock, Settings()) is True
    ft_mock.dropindex.assert_awaited_once_with(delete_documents=False)
    ft_mock.create_index.assert_awaited_once()
    schema_names = [f.name for f in ft_mock.create_index.call_args.kwargs["fields"]]
    for tag in ("user_tag", "sys_tag", "route_tag", "model_tag"):
        assert tag in schema_names


@pytest.mark.anyio
async def test_ensure_vector_index_handles_resp3_dicts_and_dim_mismatch() -> None:
    from src.cache.redis_client import ensure_vector_index

    # Valid RESP3 dict attributes with matching dim=384 must NOT drop/recreate the index
    valid_attrs = [
        {"identifier": "user_tag", "attribute": "user_tag", "type": "TAG"},
        {"identifier": "sys_tag", "attribute": "sys_tag", "type": "TAG"},
        {"identifier": "route_tag", "attribute": "route_tag", "type": "TAG"},
        {"identifier": "model_tag", "attribute": "model_tag", "type": "TAG"},
        {"identifier": "vector", "attribute": "vector", "type": "VECTOR", "dim": 384},
    ]
    ft_ok = MagicMock()
    ft_ok.info = AsyncMock(return_value={"attributes": valid_attrs})
    ft_ok.dropindex = AsyncMock(return_value=True)
    ft_ok.create_index = AsyncMock(return_value=True)
    redis_ok = MagicMock()
    redis_ok.ft.return_value = ft_ok
    assert await ensure_vector_index(redis_ok, Settings()) is True
    ft_ok.dropindex.assert_not_awaited()
    ft_ok.create_index.assert_not_awaited()

    # Mismatched vector dim (e.g. 768 vs 384) must drop & recreate
    wrong_dim = [*valid_attrs[:-1], {"identifier": "vector", "attribute": "vector", "type": "VECTOR", "dim": 768}]
    ft_dim = MagicMock()
    ft_dim.info = AsyncMock(return_value={"attributes": wrong_dim})
    ft_dim.dropindex = AsyncMock(return_value=True)
    ft_dim.create_index = AsyncMock(return_value=True)
    redis_dim = MagicMock()
    redis_dim.ft.return_value = ft_dim
    assert await ensure_vector_index(redis_dim, Settings()) is True
    ft_dim.dropindex.assert_awaited_once_with(delete_documents=False)
    ft_dim.create_index.assert_awaited_once()


@pytest.mark.anyio
async def test_exact_hash_fast_path_and_miss_similarity_visibility() -> None:
    settings = Settings()
    # 1. Exact fast path checks multi-route in a single pipeline (CLOUD miss -> LOCAL hit) without HNSW search
    redis_mock, ft_mock = _make_redis_mock()
    pipe_mock = MagicMock()
    pipe_mock.__aenter__ = AsyncMock(return_value=pipe_mock)
    pipe_mock.__aexit__ = AsyncMock(return_value=None)
    pipe_mock.execute = AsyncMock(
        return_value=[
            [None, None, None, None, None],  # CLOUD miss
            [b"Long exact prompt", b"Exact cached answer", b"alice", b"", b"LOCAL"],  # LOCAL hit
        ]
    )
    redis_mock.pipeline.return_value = pipe_mock

    cache = SemanticCache(redis_mock, settings)
    exact_res = await cache.lookup(
        "Long exact prompt", None, user="alice", allowed_routes=("CLOUD", "LOCAL"), semantic_lookup=False
    )
    assert exact_res.hit is True
    assert exact_res.answer == "Exact cached answer"
    assert exact_res.similarity == 1.0
    ft_mock.search.assert_not_awaited()

    # 2. Exact fast path fails CLOSED on missing metadata fields, prompt hash collision, or wrong tenant
    for bad_row in (
        [b"Long exact prompt", b"ans", None, b"", b"LOCAL"],  # missing user metadata
        [b"Different colliding prompt", b"ans", b"alice", b"", b"LOCAL"],  # hash collision
        [b"Long exact prompt", b"ans", b"bob", b"", b"LOCAL"],  # cross-tenant leak
    ):
        r_bad, _ = _make_redis_mock(hmget_val=bad_row)
        res_bad = await SemanticCache(r_bad, settings).lookup(
            "Long exact prompt", None, user="alice", route="LOCAL", semantic_lookup=False
        )
        assert res_bad.hit is False

    # 3. store(..., vector=None) omits "vector" and hashes route_tag safely (no raw punctuation)
    pipe_store = MagicMock()
    pipe_store.__aenter__ = AsyncMock(return_value=pipe_store)
    pipe_store.__aexit__ = AsyncMock(return_value=None)
    pipe_store.execute = AsyncMock(return_value=[True, True])
    r_store, _ = _make_redis_mock()
    r_store.pipeline.return_value = pipe_store
    await SemanticCache(r_store, settings).store("Long prompt", "Answer", None, "", "CLOUD", "alice")
    stored_map = pipe_store.hset.call_args.kwargs["mapping"]
    assert "vector" not in stored_map
    assert stored_map["route"] == "CLOUD"
    assert stored_map["route_tag"] != "CLOUD" and len(stored_map["route_tag"]) == 8

    # 4. Normal semantic miss below threshold still surfaces best neighbor similarity for debugging
    near_doc = SimpleNamespace(
        prompt="Unrelated neighbor",
        system_prompt="",
        route="LOCAL",
        user="",
        answer="Some answer",
        vector_distance="0.22",  # similarity = 0.78 < 0.88
    )
    redis_miss, _ = _make_redis_mock(docs=[near_doc])
    miss_res = await SemanticCache(redis_miss, settings).lookup("Fresh query", b"\x00" * 1536, route="LOCAL")
    assert miss_res.hit is False
    assert miss_res.guardrail_blocked is False
    assert miss_res.similarity == pytest.approx(0.78)


def test_slice_for_embed_preserves_head_and_tail_of_long_prompts() -> None:
    long_text = "HEAD_MARKER " + ("x " * 1500) + " TAIL_QUESTION_MARKER"
    sliced = slice_for_embed(long_text, max_chars=2000)
    assert len(sliced) <= 2000
    assert "HEAD_MARKER" in sliced
    assert "TAIL_QUESTION_MARKER" in sliced
    assert slice_for_embed("abcdef", max_chars=0) == ""
    assert slice_for_embed("abcdef", max_chars=1) == "a"
    assert slice_for_embed("abcdef", max_chars=2) == "ab"


@pytest.mark.anyio
async def test_aembed_recovers_after_flush_task_cancelled() -> None:
    import asyncio

    embedder = OnnxEmbedder(
        "fake-onnx",
        384,
        model=SimpleNamespace(embed=lambda texts: (np.ones(384, dtype=np.float32) for _ in texts)),
    )
    t1 = asyncio.create_task(embedder.aembed("cancelled prompt"))
    await asyncio.sleep(0)  # t1 schedules _flush_task and waits on shield(fut)
    assert embedder._flush_task is not None
    embedder._flush_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(t1, timeout=1.0)

    # Embedder must not stay wedged after cancellation
    vec = await asyncio.wait_for(embedder.aembed("fresh prompt"), timeout=1.0)
    assert len(vec) == 384 * 4





