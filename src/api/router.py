"""POST /v1/chat/completions — the 4-stage gateway pipeline."""
import logging
import time
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, Response

from src.api.dependencies import GatewayServices, authenticate_and_rate_limit, get_services
from src.api.schemas import (
    AssistantMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    GatewayMetadata,
    Usage,
)
from src.routing.classifier import RouteTier
from src.routing.router import RouteTarget

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

ServicesDep = Annotated[GatewayServices, Depends(get_services)]
UserDep = Annotated[str, Depends(authenticate_and_rate_limit)]
_MAX_CACHEABLE_CHARS = 1000


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


def _set_trace_headers(response: Response, route: str, latency_ms: float, cache_hit: bool) -> None:
    response.headers["X-Gateway-Route"] = route
    response.headers["X-Gateway-Latency-Ms"] = str(latency_ms)
    response.headers["X-Gateway-Cache-Hit"] = str(cache_hit).lower()


async def _embed_safe(services: GatewayServices, prompt: str) -> tuple[bytes | None, float | None]:
    """Embed prompt; any ONNX failure degrades to a cache/semantic bypass, never a 500."""
    embed_start = time.perf_counter()
    try:
        return await services.embedder.aembed(prompt), _elapsed_ms(embed_start)
    except Exception as exc:
        logger.warning("embedding_failed_cache_bypassed", extra={"error": str(exc)})
        return None, None


@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    response_model_exclude_none=True,
)
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    services: ServicesDep,
    user: UserDep,
) -> ChatCompletionResponse:
    
    if body.stream:
        raise HTTPException(status_code=400, detail="stream=true is not supported yet.")

    start = time.perf_counter()
    request.state.start_time = start
    stats, settings, breaker = services.stats, services.settings, services.router.breaker
    simulate_outage = body.simulate_cloud_outage and settings.allow_outage_simulation
    cache_owner = user if settings.api_keys else ""  # per-tenant cache with keys; shared cache when auth is off
    turns = body.to_turns()
    prompt = "\n".join(t.content for t in turns if t.role == "user")
    system_prompt = "\n".join(t.content for t in turns if t.role == "system")

    # --- Stage 1 & 2: embed, classify tier, and look up tier-isolated semantic cache ---
    use_cache = (
        not simulate_outage
        and body.max_tokens is None
        and body.temperature is None
        and [t.role for t in turns if t.role != "system"] == ["user"]
        # MiniLM reads only ~256 tokens; longer prompts with different tails embed identically
        and len(prompt) <= _MAX_CACHEABLE_CHARS
    )
    need_vector = use_cache or not services.router.is_explicit_override(body.model)
    vector, embed_ms = await _embed_safe(services, prompt) if need_vector else (None, None)
    stats.record_embed(embed_ms)
    complexity = services.router.classify(prompt, vector=vector, model=body.model)
    target_route = RouteTarget.CLOUD if complexity.tier is RouteTier.CLOUD_FRONTIER else RouteTarget.LOCAL
    lookup = (
        await services.cache.lookup(
            prompt, vector, system_prompt=system_prompt, route=target_route, user=cache_owner
        )
        if use_cache and vector is not None
        else None
    )

    if lookup is not None and lookup.guardrail_blocked:
        stats.record_guardrail_block()
        
    if lookup is not None and lookup.hit and lookup.answer is not None:
        latency_ms = _elapsed_ms(start)
        est_prompt = max(1, len(prompt) // 4)
        est_completion = max(1, len(lookup.answer) // 4)
        saved_usd = settings.cloud_token_cost(est_prompt, est_completion)
        similarity_score = round(lookup.similarity or 0.0, 3)
        stats.record_cache_hit(
            RouteTarget.CACHE,
            latency_ms,
            saved_usd,
            breaker.state,
            user=user,
            model=RouteTarget.CACHE,
            onnx_embed_ms=embed_ms,
            complexity_score=complexity.score,
            complexity_breakdown=complexity.breakdown,
            similarity_score=similarity_score,
        )
        logger.info(
            "chat_completion",
            extra={"route": RouteTarget.CACHE, "latency_ms": latency_ms, "cache_hit": True, "score": complexity.score},
        )
        _set_trace_headers(response, RouteTarget.CACHE, latency_ms, cache_hit=True)
        return ChatCompletionResponse(
            model=RouteTarget.CACHE,
            choices=[Choice(message=AssistantMessage(content=lookup.answer))],
            gateway_metadata=GatewayMetadata(
                routed_to=RouteTarget.CACHE,
                latency_ms=latency_ms,
                cost_usd=0.0,
                cache_hit=True,
                circuit_breaker_state=breaker.state,
                onnx_embed_ms=embed_ms,
                matched_prompt=lookup.matched_prompt,
                similarity_score=similarity_score,
                complexity_score=complexity.score,
                complexity_breakdown=complexity.breakdown,
            ),
        )

    # --- Stage 3: dispatch with circuit breaker (UpstreamError -> 503 via exception handler) ---
    dispatch = await services.router.dispatch(
        turns,
        complexity.tier,
        simulate_outage,
        max_tokens=body.max_tokens,
        temperature=body.temperature,
    )

    # --- Stage 4: background cache write (never cache degraded failover or truncated answers) ---
    if (
        use_cache
        and vector is not None
        and not dispatch.failover_triggered
        and dispatch.result.finish_reason == "stop"
    ):
        background_tasks.add_task(
            services.cache.store, prompt, dispatch.result.text, vector, system_prompt, dispatch.route, cache_owner
        )

    latency_ms = _elapsed_ms(start)
    p_tok, c_tok = dispatch.result.prompt_tokens, dispatch.result.completion_tokens
    cloud_baseline = settings.cloud_token_cost(p_tok, c_tok)
    guardrail_blocked = bool(lookup is not None and lookup.guardrail_blocked)
    similarity_score = round(lookup.similarity, 3) if lookup is not None and lookup.similarity is not None else None
    stats.record_dispatch(
        dispatch.route,
        latency_ms,
        cloud_baseline - dispatch.cost_usd,
        breaker.state,
        failover=dispatch.failover_triggered,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        cost_usd=dispatch.cost_usd,
        user=user,
        model=dispatch.result.model,
        onnx_embed_ms=embed_ms,
        complexity_score=complexity.score,
        complexity_breakdown=complexity.breakdown,
        similarity_score=similarity_score,
        guardrail_blocked=guardrail_blocked,
    )
    logger.info(
        "chat_completion",
        extra={"route": dispatch.route, "latency_ms": latency_ms, "cache_hit": False, "score": complexity.score},
    )
    _set_trace_headers(response, dispatch.route, latency_ms, cache_hit=False)
    usage = Usage(
        prompt_tokens=dispatch.result.prompt_tokens,
        completion_tokens=dispatch.result.completion_tokens,
        total_tokens=dispatch.result.prompt_tokens + dispatch.result.completion_tokens,
    )
    return ChatCompletionResponse(
        model=dispatch.result.model,
        choices=[
            Choice(
                message=AssistantMessage(content=dispatch.result.text),
                finish_reason=dispatch.result.finish_reason,
            )
        ],
        usage=usage,
        gateway_metadata=GatewayMetadata(
            routed_to=dispatch.route,
            latency_ms=latency_ms,
            cost_usd=dispatch.cost_usd,
            cache_hit=False,
            failover_triggered=dispatch.failover_triggered,
            guardrail_blocked=True if guardrail_blocked else None,
            circuit_breaker_state=breaker.state,
            onnx_embed_ms=embed_ms,
            matched_prompt=lookup.matched_prompt if guardrail_blocked else None,
            similarity_score=similarity_score,
            complexity_score=complexity.score,
            complexity_breakdown=complexity.breakdown,
        ),
    )
