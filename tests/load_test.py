"""Concurrent mixed-prompt load test measuring per-route p50/p95 latency and throughput."""
import argparse
import asyncio
import time
import uuid
from collections import defaultdict

import httpx

from src.config import get_settings

_SEED_PROMPTS = (
    "Summarize in one brief sentence why customer support tickets need priority tags.",
    "Summarize in one brief sentence what an HTTP status 429 response means for an API client.",
    "Format as bullet points two brief tips for writing a polite out-of-office email reply.",
)

_PARAPHRASE_PROMPTS = (
    "Summarize in one brief sentence why customer support tickets require priority tags.",
    "Summarize in one brief sentence what an HTTP 429 status response means for an API client.",
    "Format as bullet points two brief tips for drafting a polite out-of-office email reply.",
)

_GUARDRAIL_TRAP_PROMPTS = (
    "Summarize in one brief sentence what an HTTP status 503 response means for an API client.",
    "Summarize in one brief sentence why customer support tickets never need priority tags.",
)

_SIMPLE_PROMPTS = (
    "Rewrite this customer complaint in a polite tone in one sentence: The billing page timed out.",
    "Fix typo and grammar in one sentence: Our deployment pipeline completed succesfuly on staging.",
    "Translate this short status update into Spanish in one sentence: The maintenance window is complete.",
)

_COMPLEX_PROMPTS = (
    "Debug this Python asyncio race condition and fix the deadlock:\n```python\nasync def worker(lock):\n    await lock.acquire()\n```",
    "Write an optimized SQL query using SELECT u.id FROM users u JOIN orders o WHERE o.status = 'paid' and analyze index trade-offs",
    "Design a distributed microservice rate limiter architecture and compare Redis token bucket vs sliding window concurrency trade-offs",
    "Implement a thread-safe LRU cache in Python and analyze its time complexity and space complexity",
)

_LONG_RAG_CONTEXT = (
    "Regional support teams observed a brief billing banner delay during morning invoice processing "
    "while replica backups finished cleanly across every zone without impacting customer checkouts. "
) * 14  # >2,200 chars to exercise _MAX_SEMANTIC_CACHE_CHARS bypass


def _alpha_word(n: int) -> str:
    chars: list[str] = []
    while True:
        chars.append(chr(ord("a") + (n % 26)))
        n //= 26
        if n == 0:
            return "".join(reversed(chars))


def _percentile(sorted_vals: list[float], q: float) -> float:
    idx = min(len(sorted_vals) - 1, int(q * len(sorted_vals)))
    return round(sorted_vals[idx], 2)


def build_mixed_prompts(total: int, tag: str) -> list[tuple[str, list[dict[str, str]]]]:
    """Build realistic multi-user message payloads aligned with per-user cache ownership: 60% cache/paraphrase, 5% traps, 15% local, 20% cloud."""
    items: list[tuple[str, list[dict[str, str]]]] = []
    for i in range(total):
        slot = i % 20
        batch_idx = i // 20
        suffix = f"{tag}-{_alpha_word(i)}"
        if slot < 6:
            seed_idx = i % len(_SEED_PROMPTS)
            user = f"user-{seed_idx + (3 if batch_idx % 2 else 0)}"
            messages = [{"role": "user", "content": f"{_SEED_PROMPTS[seed_idx]} ({tag})"}]
        elif slot < 12:
            seed_idx = i % len(_SEED_PROMPTS)
            user = f"user-{seed_idx + (3 if batch_idx % 2 else 0)}"
            messages = [{"role": "user", "content": f"{_PARAPHRASE_PROMPTS[seed_idx]} ({tag})"}]
        elif slot == 12:
            trap_idx = batch_idx % len(_GUARDRAIL_TRAP_PROMPTS)
            seed_idx = 1 if trap_idx == 0 else 0
            user = f"user-{seed_idx + (3 if batch_idx % 2 else 0)}"
            trap = _GUARDRAIL_TRAP_PROMPTS[trap_idx]
            messages = [{"role": "user", "content": f"{trap} ({tag})"}]
        elif slot == 13:
            user = f"user-{6 + (i % 44)}"
            simple = _SIMPLE_PROMPTS[batch_idx % len(_SIMPLE_PROMPTS)]
            messages = [{"role": "user", "content": f"{simple} ({suffix})"}]
        elif slot == 14:
            user = f"user-{6 + (i % 44)}"
            messages = [
                {"role": "system", "content": "You are a concise billing support assistant."},
                {"role": "user", "content": "Where can I download my monthly invoice?"},
                {"role": "assistant", "content": "Open Billing Settings and click Invoices."},
                {"role": "user", "content": f"Summarize how to receive that invoice as a PDF by email in one brief sentence. ({suffix})"},
            ]
        elif slot == 15:
            user = f"user-{6 + (i % 44)}"
            messages = [{"role": "user", "content": f"Summarize this status note in one brief sentence ({suffix}): {_LONG_RAG_CONTEXT}"}]
        else:
            user = f"user-{6 + (i % 44)}"
            messages = [{"role": "user", "content": f"{_COMPLEX_PROMPTS[i % len(_COMPLEX_PROMPTS)]} ({suffix})"}]
        items.append((user, messages))
    return items


async def run_load(
    base_url: str = "http://127.0.0.1:8000",
    concurrency: int = 50,
    total: int = 100,
    transport: httpx.AsyncBaseTransport | None = None,
    api_keys: dict[str, str] | None = None,
) -> dict[str, dict[str, float]]:
    """Warm cache seeds per owner, fire concurrent requests, and return per-route latency & RPS stats."""
    tag = "".join(chr(ord("a") + (b % 26)) for b in uuid.uuid4().bytes[:6])
    work = build_mixed_prompts(total, tag)
    if api_keys is None and transport is None:
        api_keys = get_settings().api_keys
    user_to_key = {u: k for k, u in (api_keys or {}).items()}
    fallback_keys = list((api_keys or {}).keys())

    def _headers(user: str) -> dict[str, str]:
        if user in user_to_key:
            return {"Authorization": f"Bearer {user_to_key[user]}"}
        if fallback_keys:
            idx = int(user.rsplit("-", 1)[-1]) if user.rsplit("-", 1)[-1].isdigit() else 0
            return {"Authorization": f"Bearer {fallback_keys[idx % len(fallback_keys)]}"}
        return {}

    limits = httpx.Limits(max_connections=max(100, concurrency + 10), max_keepalive_connections=concurrency)

    async with httpx.AsyncClient(
        base_url=base_url, transport=transport, timeout=120.0, limits=limits
    ) as client:
        warmup_calls = [
            client.post(
                "/v1/chat/completions",
                json={"model": "auto-router", "messages": [{"role": "user", "content": f"{seed} ({tag})"}]},
                headers=_headers(f"user-{seed_idx + offset}"),
            )
            for seed_idx, seed in enumerate(_SEED_PROMPTS)
            for offset in (0, 3)
        ]
        warmup_resps = await asyncio.gather(*warmup_calls)
        bad = [r.status_code for r in warmup_resps if r.status_code != 200]
        if bad:
            raise RuntimeError(f"Warmup failed with HTTP {bad[0]} (check API_KEYS / USER_RATE_LIMIT_BURST).")
        await asyncio.sleep(0.05)

        sem = asyncio.Semaphore(concurrency)

        async def _send(user: str, messages: list[dict[str, str]]) -> tuple[str, float]:
            async with sem:
                t0 = time.perf_counter()
                resp = await client.post(
                    "/v1/chat/completions",
                    json={"model": "auto-router", "messages": messages},
                    headers=_headers(user),
                )
                ms = (time.perf_counter() - t0) * 1000.0
                route = resp.headers.get("X-Gateway-Route") or f"HTTP_{resp.status_code}"
                return route, ms

        t_start = time.perf_counter()
        results = await asyncio.gather(*(_send(u, m) for u, m in work))
        wall_s = max(time.perf_counter() - t_start, 1e-6)

    by_route: dict[str, list[float]] = defaultdict(list)
    for route, ms in results:
        by_route[route].append(ms)
        by_route["ALL"].append(ms)

    summary: dict[str, dict[str, float]] = {}
    print(f"\nLoad test: concurrency={concurrency} total={total} wall={wall_s:.2f}s")
    print(f"{'Route':34} {'Count':>5} {'RPS':>7} {'p50(ms)':>9} {'p95(ms)':>9}")
    for route, latencies in sorted(by_route.items(), key=lambda kv: (kv[0] == "ALL", kv[0])):
        latencies.sort()
        row = {
            "count": float(len(latencies)),
            "rps": round(len(latencies) / wall_s, 2),
            "p50_ms": _percentile(latencies, 0.50),
            "p95_ms": _percentile(latencies, 0.95),
        }
        summary[route] = row
        print(f"{route:34} {int(row['count']):5d} {row['rps']:7.1f} {row['p50_ms']:9.1f} {row['p95_ms']:9.1f}")
    if "HTTP_429" in summary and len(fallback_keys) < concurrency:
        print("Note: HTTP_429 reflects per-IP/per-key rate limits; raise USER_RATE_LIMIT_BURST or configure per-user API_KEYS.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run concurrent mixed-prompt load test against the gateway.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=50)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--api-key", default=None, help="Bearer token to send (overrides API_KEYS from .env).")
    args = parser.parse_args()
    keys = {args.api_key: "cli-user"} if args.api_key else None
    asyncio.run(run_load(base_url=args.url, concurrency=args.concurrency, total=args.requests, api_keys=keys))


if __name__ == "__main__":
    main()
