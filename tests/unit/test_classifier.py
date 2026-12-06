"""Complexity scorer unit tests: calibrated logistic probe, structural features, and centroid fallback."""
import numpy as np
import pytest

from src.routing.classifier import (
    RouteTier,
    RouterProbe,
    build_semantic_centroids,
    load_router_probe,
    score_prompt_complexity,
)

THRESHOLD = 0.50


def test_long_but_easy_prompt_routes_local() -> None:
    prompt = (
        "Please fix typos and summarize this in bullet points: we deployed the new caching "
        "layer yesterday and latency dropped by 40 percent across all endpoints"
    )
    result = score_prompt_complexity(prompt, THRESHOLD)
    assert result.score == 0.0
    assert result.tier is RouteTier.LOCAL_SMALL
    assert result.breakdown.simple_discount == -0.25


def test_short_but_hard_prompt_routes_cloud() -> None:
    result = score_prompt_complexity("Write a thread-safe singleton class in Python using def and class", THRESHOLD)
    assert result.tier is RouteTier.CLOUD_FRONTIER
    assert result.breakdown.reasoning > 0.0
    assert result.breakdown.code_syntax >= 0.45


def test_code_block_saturates_code_score() -> None:
    result = score_prompt_complexity("Debug this:\n```python\nprint(x)\n```", THRESHOLD)
    assert result.breakdown.code_syntax >= 0.45
    assert result.tier is RouteTier.CLOUD_FRONTIER


def test_score_is_clamped_to_unit_interval() -> None:
    heavy = "prove derive analyze architecture concurrency deadlock " + "```code``` " + "word " * 500
    assert score_prompt_complexity(heavy, THRESHOLD).score <= 1.0
    assert score_prompt_complexity("translate hi", THRESHOLD).score >= 0.0


def test_empty_prompt_is_local() -> None:
    result = score_prompt_complexity("", THRESHOLD)
    assert result.score == 0.0
    assert result.tier is RouteTier.LOCAL_SMALL


def test_threshold_boundary_is_inclusive() -> None:
    result = score_prompt_complexity("analyze", 0.0)
    assert result.tier is RouteTier.CLOUD_FRONTIER
    exact = score_prompt_complexity("analyze", THRESHOLD).score
    assert exact > 0.0
    assert score_prompt_complexity("analyze", exact).tier is RouteTier.CLOUD_FRONTIER


@pytest.mark.parametrize(
    "prompt",
    [
        "Write a Python binary search function",
        "Write a Python function to reverse a linked list",
        "Why does my React useEffect cause an infinite loop?",
        "Design a distributed rate limiter with high scalability",
        "Derive and solve the integral of x^2 * e^x",
        "Implement an LRU cache in TypeScript",
        "Translate this Python async worker into idiomatic Rust with error handling",
        "Summarize why my Kubernetes pod is stuck in CrashLoopBackOff and how to debug it",
        "Optimize: select id from public.users join public.orders on users.id = orders.user_id",
    ],
)
def test_coding_debugging_design_and_math_prompts_route_cloud(prompt: str) -> None:
    result = score_prompt_complexity(prompt, THRESHOLD)
    assert result.score >= THRESHOLD
    assert result.tier is RouteTier.CLOUD_FRONTIER


@pytest.mark.parametrize(
    "prompt",
    [
        "Hello! How are you doing today?",
        "What is the capital of Japan?",
        "Translate 'good morning' into Spanish",
        "Summarize this short note in bullet points",
        "What is the biological function of the liver?",
        "How do I remove rust from iron tools?",
        "Give me simple instructions to make bread from scratch",
        "Where does coffee come from and how is it constructed into a drink?",
        "What is an HTTP 404 error?",
        "Who created the Python programming language?",
        "Hello {name}, welcome to our spring sale!",
    ],
)
def test_greetings_facts_and_translations_route_local(prompt: str) -> None:
    result = score_prompt_complexity(prompt, THRESHOLD)
    assert result.score < THRESHOLD
    assert result.tier is RouteTier.LOCAL_SMALL


def test_english_words_do_not_trigger_code_syntax_substrings() -> None:
    r = score_prompt_complexity("Give me simple instructions to make bread from scratch", THRESHOLD)
    assert r.breakdown.code_syntax == 0.0
    assert r.tier is RouteTier.LOCAL_SMALL

    # "construct" must not match "struct "
    r_construct = score_prompt_complexity("How do bees construct a honeycomb?", THRESHOLD)
    assert r_construct.breakdown.code_syntax == 0.0
    assert r_construct.tier is RouteTier.LOCAL_SMALL

    # Bare curly braces in templates must not trigger code syntax
    r_brace = score_prompt_complexity("Hello {name}, welcome to our newsletter!", THRESHOLD)
    assert r_brace.breakdown.code_syntax == 0.0
    assert r_brace.tier is RouteTier.LOCAL_SMALL

    r2 = score_prompt_complexity("The approved committee will compare the results of our project", THRESHOLD)
    assert r2.breakdown.reasoning > 0.0
    assert r2.tier is RouteTier.LOCAL_SMALL

    r_plural = score_prompt_complexity("Compare trade-offs between microservices and monoliths", THRESHOLD)
    assert r_plural.tier is RouteTier.CLOUD_FRONTIER

    r_dedup = score_prompt_complexity("What is an algorithm? List two algorithms.", THRESHOLD)
    assert r_dedup.tier is RouteTier.LOCAL_SMALL

    r_english = score_prompt_complexity(
        "What class of animal is a frog and why do countries import coffee?", THRESHOLD
    )
    assert r_english.breakdown.code_syntax == 0.0
    assert r_english.tier is RouteTier.LOCAL_SMALL

    for prose in (
        "Where do you live in the summer or winter?",
        "Please select a birthday gift from this list",
        "Select apples, bananas, and cherries",
        "Select one (or two) options for lunch",
        "Select a hotel from Expedia where breakfast is free",
        "Write a polite email to express my thanks briefly",
        "Write a note before we go to dinner",
        "Write a swift apology to my friend",
        "Fix the rust on my bicycle chain",
        "How do cats react to catnip?",
        "Compare where people live in the summer or winter",
    ):
        r_prose = score_prompt_complexity(prose, THRESHOLD)
        assert r_prose.breakdown.code_syntax == 0.0, f"Unexpected code_syntax on: {prose}"
        assert r_prose.tier is RouteTier.LOCAL_SMALL, f"Unexpected CLOUD on: {prose}"

    # C++ and C# must match cleanly (not broken by trailing \b after +/#)
    r_cpp = score_prompt_complexity("Write a lock-free queue parser in C++", THRESHOLD)
    assert r_cpp.breakdown.code_syntax >= 0.45
    assert r_cpp.tier is RouteTier.CLOUD_FRONTIER

    r_sql = score_prompt_complexity(
        "Optimize and analyze: select id, email from public.users join public.orders on users.id = orders.user_id where active = 1",
        THRESHOLD,
    )
    assert r_sql.breakdown.code_syntax >= 0.25
    assert r_sql.tier is RouteTier.CLOUD_FRONTIER


def test_system_prompt_and_long_tail_context_route_cloud() -> None:
    r_sys = score_prompt_complexity(
        "Process this payload.",
        THRESHOLD,
        system_prompt="You are a principal security auditor. Strictly validate invariants and return valid JSON schema.",
    )
    assert r_sys.tier is RouteTier.CLOUD_FRONTIER

    # Benign 50-word friendly assistant persona must NOT push "Hello!" to CLOUD
    benign_sys = (
        "You are a warm, polite, and helpful everyday assistant for our community portal. "
        "Always speak clearly in friendly plain language, greet visitors kindly, avoid jargon, "
        "keep answers concise, and never make up dates or locations when answering general questions."
    )
    r_benign = score_prompt_complexity("Hello!", THRESHOLD, system_prompt=benign_sys)
    assert r_benign.tier is RouteTier.LOCAL_SMALL

    long_prefix = "This is harmless background narrative about a bakery. " * 120
    r_tail = score_prompt_complexity(
        long_prefix + "\nDebug the deadlock and race condition in this Go mutex code.",
        THRESHOLD,
        turn_count=3,
    )
    assert r_tail.tier is RouteTier.CLOUD_FRONTIER


def test_semantic_prototype_boost_routes_complex_vector_to_cloud() -> None:
    dim = 384
    complex_vec = np.zeros(dim, dtype=np.float32)
    complex_vec[0] = 1.0
    simple_vec = np.zeros(dim, dtype=np.float32)
    simple_vec[1] = 1.0
    centroids = build_semantic_centroids([complex_vec.tobytes()], [simple_vec.tobytes()])

    result = score_prompt_complexity(
        "Build a custom parser for nested expressions",
        THRESHOLD,
        vector=complex_vec.tobytes(),
        centroids=centroids,
    )
    assert result.breakdown.semantic > 0.30
    assert result.tier is RouteTier.CLOUD_FRONTIER


def test_calibrated_logistic_probe_scoring_and_loading() -> None:
    dim = 384
    w_emb = np.zeros(dim, dtype=np.float32)
    w_emb[0] = 3.0
    w_emb[1] = -3.0
    probe = RouterProbe(
        model_name="test-model",
        w_emb=w_emb,
        w_struct=np.array([0.5, 2.0, 1.5, -1.5, 0.5, 1.0], dtype=np.float32),
        bias=0.0,
    )
    v_complex = np.zeros(dim, dtype=np.float32)
    v_complex[0] = 1.0
    v_simple = np.zeros(dim, dtype=np.float32)
    v_simple[1] = 1.0

    r_cloud = score_prompt_complexity("General prompt", THRESHOLD, vector=v_complex.tobytes(), probe=probe)
    assert r_cloud.score > 0.90
    assert r_cloud.tier is RouteTier.CLOUD_FRONTIER
    assert r_cloud.breakdown.semantic == 3.0

    r_local = score_prompt_complexity("General prompt", THRESHOLD, vector=v_simple.tobytes(), probe=probe)
    assert r_local.score < 0.10
    assert r_local.tier is RouteTier.LOCAL_SMALL
    assert r_local.breakdown.semantic == -3.0

    # Shipped router_weights.json loads cleanly, scores without error, and ignores malformed/Inf vectors
    shipped = load_router_probe(expected_model="BAAI/bge-small-en-v1.5", expected_dim=384)
    assert shipped is not None
    assert shipped.embedding_dim == 384
    assert load_router_probe(expected_model="some/other-model", expected_dim=384) is None

    # Malformed byte length or Inf/NaN vector falls back gracefully instead of raising ValueError/NaN
    r_bad_bytes = score_prompt_complexity("Hello", THRESHOLD, vector=b"short", probe=shipped)
    assert 0.0 <= r_bad_bytes.score <= 1.0
    inf_vec = np.full(384, np.inf, dtype=np.float32).tobytes()
    r_inf = score_prompt_complexity("Hello", THRESHOLD, vector=inf_vec, probe=shipped)
    assert 0.0 <= r_inf.score <= 1.0
