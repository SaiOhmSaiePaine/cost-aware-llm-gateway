# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

React + TypeScript + Vite (served locally or via Docker alongside the existing Python/FastAPI backend).

## Users

- **Primary:** ML/platform engineers and SREs operating the LLM gateway — testing prompts, inspecting live routing and semantic-cache decisions, verifying guardrail and circuit-breaker behavior, and monitoring cost/latency telemetry.

## Product Purpose

An OpenAI-compatible, cost-aware LLM API gateway (`llm-gateway`) paired with an interactive operations web UI. The gateway reduces inference costs and tail latency via sub-10ms ONNX semantic caching, deterministic cache guardrails, multi-factor complexity routing between a local/fast tier and a cloud tier, and automated circuit-breaker failover. The web UI lets operators run real prompts, trigger controlled edge cases (paraphrase cache hits, guardrail traps, simulated cloud outages), watch the 4-stage pipeline execute, and inspect live FinOps and SRE telemetry.

## Positioning

Combines CPU-only ONNX (`FastEmbed`) semantic caching with deterministic numeric/year/negation guardrails, sub-millisecond hybrid lexical + semantic complexity scoring (`S` in `[0.0, 1.0]`), and a 3-state circuit breaker (`CLOSED` -> `OPEN` -> `HALF_OPEN`) that fails over automatically from cloud (Google Gemini) to local (Ollama / vLLM) — exposed with OpenAI SDK parity and per-request pipeline metadata (`gateway_metadata` and `X-Gateway-*` headers).

## Operating Context

- **Live backend integration:** Wired strictly to the running FastAPI gateway (`POST /v1/chat/completions`, `GET /v1/admin/stats`, `GET /v1/admin/recent`, `GET /health`).
- **Deployment stack:** Runs locally or via `docker-compose.yml` alongside Redis Stack (HNSW vector cache), FastAPI gateway, Ollama/vLLM local tier, Prometheus, and a pre-provisioned Grafana dashboard.
- **Operator workflows:** Interactive prompt testing with repeatable scenario presets, live pipeline stage inspection, and real-time cost/latency/trace review.

## Capabilities and Constraints

- **Prompt Runner (Left):**
  - Prompt input, optional model override (`auto-router` default), and a "Simulate Cloud Outage" toggle (`simulate_cloud_outage`).
  - Five one-click scenario presets:
    1. Simple -> Local/Fast
    2. Complex -> Cloud
    3. Paraphrase -> Semantic Cache Hit
    4. Guardrail Trap (2024 vs 2025)
    5. Outage -> Circuit Breaker Failover
- **Live 4-Stage Pipeline Visualizer (Right):**
  - Animated flow: `ONNX Embed -> Redis HNSW + Guardrails -> Complexity Scorer -> Circuit Breaker -> Cache / Fast Tier / Cloud Tier`.
  - Highlights the active execution path and surfaces `onnx_embed_ms`, `similarity_score`, `guardrail_blocked`, `complexity_score` + `complexity_breakdown`, `circuit_breaker_state`, and `failover_triggered`.
- **Live Telemetry & Recent Requests (Bottom):**
  - Route distribution (`CACHE` / `LOCAL` / `CLOUD`), latency by tier, and cumulative Actual Cost vs. Cloud Baseline Saved (`$`).
  - Clickable Recent Requests trace table (up to 30 newest traces from `GET /v1/admin/recent`; raw prompt text is intentionally omitted by the backend).
- **Health & Graceful Degradation:**
  - Clear status badges for Redis, Fast Tier backend, and Circuit Breaker state.
  - Graceful error handling when any tier is unavailable (`degraded` Redis cache bypass, `503` upstream unavailable, `429` local overloaded or rate limited).
- **Technical constraints & open decisions:**
  - Must use real gateway endpoints only — no fabricated telemetry or fake pipeline runs.
  - Auth: UI key-entry dialog stored in `sessionStorage` only (never baked into `VITE_*` env vars); sends separate `Authorization: Bearer` / `X-API-Key` headers for chat (`API_KEYS`) and admin (`/v1/admin/*` via `ADMIN_API_KEY`) when auth is enabled on the gateway.
  - Single-worker in-process stats (`GatewayStats`) reset on gateway restart; Prometheus/Grafana hold long-term series.
  - Formal external brand name is undecided (currently uses `Cost-Aware LLM Gateway & Semantic Caching Proxy` / `llm-gateway`).

## Evidence on Hand

- **Live API & schemas:** `src/api/router.py`, `src/api/health.py`, `src/api/schemas.py`, `src/telemetry/stats.py`
- **Existing diagrams & observability assets:** `architecture.drawio`, `config/grafana_dashboard.json`, `README.md`
- **Verification scripts:** `tests/load_test.py`, `test_openai_sdk.py`
- **Absences (do not fabricate):** No customer testimonials, case studies, external logos, or published marketing benchmarks.

## Product Principles

1. **Live truth over mock chrome:** Every pipeline highlight, status badge, trace row, and cost/latency figure comes directly from real gateway responses.
2. **Make routing decisions legible:** Surface the exact numbers and flags (`onnx_embed_ms`, `similarity_score`, `guardrail_blocked`, `complexity_score`, `circuit_breaker_state`, `failover_triggered`) that explain why a prompt took its path.
3. **One-click repeatability for edge cases:** Keep core verification scenarios (cache hit, guardrail trap, cloud outage failover) immediately runnable so operators can prove gateway behavior on demand.
4. **Stay operational during partial failure:** When Redis, the fast tier, or the cloud tier degrades or errors, report exact tier health and error states cleanly instead of breaking the console.
