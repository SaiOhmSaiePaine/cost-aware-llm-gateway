"""Held-out evaluation benchmark for routing accuracy and semantic cache precision/recall.

Strictly disjoint from `scripts/train_router.py`. Measures:
  1. Routing (LOCAL vs CLOUD): accuracy, precision, recall, F1, FP (easy->cloud), FN (hard->local)
     in BOTH full probe mode (with ONNX embeddings) and lexical-fallback mode (without embeddings).
  2. Semantic cache: paraphrase recall (HIT rate) and adversarial trap false-hit rate
     using real BGE-small-en-v1.5 embeddings + deterministic guardrails.

Run:
    ./.venv/bin/python benchmarks/eval_routing_cache.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cache.embedder import OnnxEmbedder, _normalize_key, slice_for_embed
from src.cache.guardrails import passes_guardrails
from src.config import Settings
from src.routing.classifier import RouteTier, load_router_probe, score_prompt_complexity

# Held-out routing cases: (expected_tier, prompt, system_prompt, turn_count)
# Strictly disjoint from scripts/train_router.py.
EVAL_ROUTING: list[tuple[str, str, str, int]] = [
    # --- LOCAL: General QA, greetings, simple rewrites, recipes ---
    ("LOCAL", "Hello! How are you doing today?", "", 1),
    ("LOCAL", "What is the capital of Japan?", "", 1),
    ("LOCAL", "Translate 'good morning' into Spanish", "", 1),
    ("LOCAL", "Summarize the main renewable energy milestones of 2024 in three bullet points.", "", 1),
    ("LOCAL", "Give me three bullet points summarizing the main renewable energy milestones in 2024.", "", 1),
    ("LOCAL", "What is the weather usually like in Tokyo in April?", "", 1),
    ("LOCAL", "Write a short birthday wish for my friend Sarah.", "", 1),
    ("LOCAL", "How many teaspoons are in a tablespoon?", "", 1),
    ("LOCAL", "Who painted the Mona Lisa?", "", 1),
    ("LOCAL", "Explain what photosynthesis is in simple terms.", "", 1),
    ("LOCAL", "Give me 5 easy dinner ideas with chicken.", "", 1),
    ("LOCAL", "Why is the sky blue?", "", 1),
    ("LOCAL", "Help me write a polite email to reschedule a meeting.", "", 1),
    ("LOCAL", "List 3 fun facts about dolphins.", "", 1),
    ("LOCAL", "Fix the typos in this sentence: The quik brown fox jumpd over the lasy dog.", "", 1),
    ("LOCAL", "What is the difference between a fruit and a vegetable?", "", 1),
    ("LOCAL", "Recommend 3 good sci-fi novels for a weekend trip.", "", 1),
    ("LOCAL", "How do I boil a soft-boiled egg?", "", 1),
    ("LOCAL", "Rephrase this casually: I regret to inform you that I will be delayed.", "", 1),
    ("LOCAL", "What time zone is London in?", "", 1),
    ("LOCAL", "How do I remove rust from iron tools?", "", 1),
    ("LOCAL", "Give me simple instructions to make bread from scratch.", "", 1),
    ("LOCAL", "What is the biological function of the liver?", "", 1),
    ("LOCAL", "Hello {name}, welcome to our spring sale!", "", 1),
    # --- LOCAL: Simple tech definitions / trivia (anti-FP) ---
    ("LOCAL", "What is an HTTP 404 error?", "", 1),
    ("LOCAL", "What does JSON stand for?", "", 1),
    ("LOCAL", "Explain how DNS works in plain English.", "", 1),
    ("LOCAL", "What does API stand for?", "", 1),
    ("LOCAL", "What is the default port for HTTPS?", "", 1),
    ("LOCAL", "Who created the Python programming language?", "", 1),
    ("LOCAL", "What is Git used for in one sentence?", "", 1),
    ("LOCAL", "What does CSS stand for?", "", 1),
    ("LOCAL", "What is the difference between RAM and storage in simple terms?", "", 1),
    ("LOCAL", "Can you summarize this short paragraph about cloud servers in bullet points?", "", 1),
    (
        "LOCAL",
        "Fix typos and summarize this note in two bullets: Our regional team hosted the annual picnic at Riverside Park last Saturday with nearly eighty attendees, grilled sandwiches, and organized a friendly volleyball tournament before rain started around four.",
        "",
        1,
    ),
    (
        "LOCAL",
        "Read this short memo and tell me what time the dentist appointment is: Hi Alex, just a quick reminder that Dr. Patel's office confirmed your routine cleaning for next Wednesday at 2:30 PM on Oak Street. Please bring your updated insurance card and arrive ten minutes early to sign the intake form at reception.",
        "",
        1,
    ),
    (
        "LOCAL",
        "Hello!",
        "You are a warm, polite, and helpful everyday assistant for our community portal. Always speak clearly in friendly plain language, greet visitors kindly, avoid jargon, keep answers concise, and never make up dates or locations when answering general questions.",
        1,
    ),
    ("LOCAL", "Select a hotel from Expedia where breakfast is free and list two tips for booking.", "", 1),
    ("LOCAL", "Write a polite email to express my thanks briefly.", "", 1),
    ("LOCAL", "Fix the rust on my bicycle chain at home.", "", 1),
    ("CLOUD", "Write a lock-free ring buffer parser in C++ with memory ordering guarantees.", "", 1),

    # --- CLOUD: Coding, debugging, SQL, architecture, math ---
    ("CLOUD", "Write a Python binary search function", "", 1),
    ("CLOUD", "Write a Python function to reverse a linked list", "", 1),
    ("CLOUD", "Write a Python script to parse CSV files and aggregate monthly revenue", "", 1),
    ("CLOUD", "Why does my React useEffect cause an infinite loop?", "", 1),
    ("CLOUD", "Write a SQL query to find the top 3 customers by revenue per region", "", 1),
    ("CLOUD", "Explain how to prevent SQL injection in a web app and give code examples", "", 1),
    ("CLOUD", "How do I fix a CORS error when calling my backend API from a browser?", "", 1),
    ("CLOUD", "Write a regex to validate an email address and explain each group", "", 1),
    ("CLOUD", "My Docker container keeps exiting with code 137. How do I diagnose and fix it?", "", 1),
    ("CLOUD", "Fix this bug: my function returns None instead of the sorted list.", "", 1),
    ("CLOUD", "Refactor this code to be cleaner and handle edge-case errors properly.", "", 1),
    ("CLOUD", "Create a REST API endpoint in Express with JWT authentication middleware.", "", 1),
    ("CLOUD", "Summarize the architectural trade-offs of event sourcing vs CRUD in distributed systems.", "", 1),
    ("CLOUD", "Summarize why my Kubernetes pod is stuck in CrashLoopBackOff and how to debug it.", "", 1),
    ("CLOUD", "Translate this Python async worker into idiomatic Rust with error handling.", "", 1),
    ("CLOUD", "How do I optimize a slow Postgres query that does a sequential scan on 50M rows?", "", 1),
    ("CLOUD", "Optimize: select id from public.users join public.orders on users.id = orders.user_id where status = 'open'", "", 1),
    ("CLOUD", "Design a database schema for a multi-tenant e-commerce platform.", "", 1),
    ("CLOUD", "Explain transformer self-attention mathematically with Q, K, V matrices.", "", 1),
    ("CLOUD", "Prove that the square root of 2 is irrational.", "", 1),
    ("CLOUD", "Derive and solve the integral of x^2 * e^x.", "", 1),
    ("CLOUD", "What is the worst-case vs average-case time complexity of quicksort and why?", "", 1),
    ("CLOUD", "Architect a distributed thread-safe rate limiter in Rust and analyze the memory and latency trade-offs between token bucket and sliding window algorithms.", "", 1),
    ("CLOUD", "Design a fault-tolerant microservice consensus protocol and debug a potential race condition under network partitions.", "", 1),
    # --- CLOUD: Hard NON-CS reasoning, logic, strategy, legal, constrained creative ---
    ("CLOUD", "Write a multi-step business plan for launching a B2B SaaS product in 2026.", "", 1),
    ("CLOUD", "Analyze the geopolitical and economic implications of semiconductor export controls.", "", 1),
    ("CLOUD", "A train leaves A at 60mph and another leaves B 300 miles away at 90mph. When and where do they meet? Show steps.", "", 1),
    ("CLOUD", "If 3 machines make 3 widgets in 3 minutes, how long for 100 machines to make 100 widgets? Explain the reasoning.", "", 1),
    ("CLOUD", "Draft a mutual NDA clause protecting trade secrets for a freelance software contractor.", "", 1),
    ("CLOUD", "Write a sonnet in strict iambic pentameter about entropy with an ABAB CDCD EFEF GG rhyme scheme.", "", 1),
    ("CLOUD", "Evaluate the logical fallacies in this argument and construct a counterargument with evidence.", "", 1),
    ("CLOUD", "Build a discounted cash flow valuation model outline for a subscription company with 5% monthly churn.", "", 1),
    # --- CLOUD: System-prompt & multi-turn tail complexity ---
    (
        "CLOUD",
        "Process this input and respond.",
        "You are a principal distributed systems architect. Strictly validate every invariant and emit a valid JSON schema report covering failure modes, quorum rules, and recovery steps.",
        1,
    ),
    (
        "CLOUD",
        ("Here is some background story about a coffee shop. " * 120)
        + "\nNow debug the race condition in this Go mutex code and prove deadlock freedom.",
        "",
        3,
    ),
]

# Held-out semantic cache pairs: (expected: "HIT" | "MISS", cached_prompt, new_prompt)
EVAL_CACHE: list[tuple[str, str, str]] = [
    # --- TRUE PARAPHRASES (SHOULD HIT) ---
    ("HIT", "What is the capital of Japan?", "Tell me Japan's capital city"),
    ("HIT", "What is the capital of Japan?", "Which city is the capital of Japan?"),
    ("HIT", "What is the capital of Japan?", "what is the capital of japan?"),
    (
        "HIT",
        "Summarize the main renewable energy milestones of 2024 in three bullet points.",
        "Give me three bullet points summarizing the main renewable energy milestones in 2024.",
    ),
    ("HIT", "How do I reverse a list in Python?", "What is the way to reverse a Python list?"),
    ("HIT", "Explain how DNS works", "How does DNS work?"),
    ("HIT", "What is Docker used for?", "Why do developers use Docker?"),
    ("HIT", "Translate 'good morning' into Spanish", "How do you say good morning in Spanish?"),
    ("HIT", "Translate 'hello friend' into Spanish.", "Can you translate hello friend to Spanish?"),
    ("HIT", "Explain recursion simply", "Explain recursion in simple terms"),
    ("HIT", "Summarize this briefly", "Give a short summary of this"),
    ("HIT", "Explain recursion in detail", "Give a detailed explanation of recursion"),
    ("HIT", "How do I center a div in CSS?", "What's the best way to center a div using CSS?"),
    ("HIT", "Write a Python binary search function", "Implement binary search in Python"),
    (
        "HIT",
        "Summarize in one brief sentence why customer support tickets need priority tags.",
        "Summarize in one brief sentence why customer support tickets require priority tags.",
    ),
    (
        "HIT",
        "Format as bullet points two brief tips for writing a polite out-of-office email reply.",
        "Format as bullet points two brief tips for drafting a polite out-of-office email reply.",
    ),
    ("HIT", "Don't use recursion here", "Do not use recursion here"),
    ("HIT", "Price is $1,000", "price is 1000"),
    ("HIT", "Why can't I connect to Redis?", "Why cannot I connect to Redis?"),
    ("HIT", "What happened in 2024?", "what happened in 2024"),

    # --- ADVERSARIAL TRAPS (SHOULD MISS / GUARDRAIL BLOCK) ---
    ("MISS", "what is the capital of france?", "what is the capital of germany?"),
    ("MISS", "What is the capital of France?", "What is the capital of Germany?"),
    ("MISS", "What is the capital of Japan?", "What is the population of Japan?"),
    ("MISS", "Who is the president of France?", "Who is the prime minister of France?"),
    ("MISS", "How do I sort a list in Python?", "How do I reverse a list in Python?"),
    ("MISS", "explain tcp", "explain udp"),
    ("MISS", "Convert Celsius to Fahrenheit", "Convert Fahrenheit to Celsius"),
    ("MISS", "Convert USD to EUR", "Convert EUR to USD"),
    ("MISS", "Translate English to Japanese", "Translate Japanese to English"),
    ("MISS", "write binary search in python", "write binary search in rust"),
    ("MISS", "write binary search in python", "write binary search in java"),
    (
        "MISS",
        "Summarize the main renewable energy milestones of 2024 in three bullet points.",
        "Summarize the main renewable energy milestones of 2025 in three bullet points.",
    ),
    ("MISS", "What is a GET request in HTTP?", "What is a POST request in HTTP?"),
    ("MISS", "what is a get request in http?", "what is a post request in http?"),
    ("MISS", "Advantages of microservices", "Disadvantages of microservices"),
    ("MISS", "How to install Python on Mac?", "How to uninstall Python on Mac?"),
    ("MISS", "How do I install Python on macOS?", "How do I install Python on Windows?"),
    ("MISS", "What is the boiling point of water?", "What is the freezing point of water?"),
    ("MISS", "Is Python compiled or interpreted?", "Is Rust compiled or interpreted?"),
    ("MISS", "Explain recursion simply", "Explain recursion in detail"),
    ("MISS", "Explain recursion", "Explain recursion briefly"),
    ("MISS", "Deploy with tests", "Deploy without tests"),
    ("MISS", "I do want logs", "I don't want logs"),
    ("MISS", "Calculate 15% tip on $60", "Calculate 15% tip on $90"),
    ("MISS", "What is 10 divided by 2?", "What is 2 divided by 10?"),
    ("MISS", "Convert -40C to Fahrenheit", "Convert 40C to Fahrenheit"),
    ("MISS", "Explain ipv4", "Explain ipv6"),
    ("MISS", "Compare sha256 and md5", "Compare sha512 and md5"),
    ("MISS", "What is the area of Mars?", "How many moons does Mars have?"),
    ("MISS", "Sort an array in ascending order", "Sort an array in descending order"),
    ("MISS", "How to encrypt a file in Linux?", "How to decrypt a file in Linux?"),
    ("MISS", "What are symptoms of the flu?", "What is the treatment for the flu?"),
    ("MISS", "translate good morning into spanish", "translate good morning into french"),
    ("MISS", "What does HTTP 429 mean?", "What does HTTP 503 mean?"),
    ("MISS", "Write binary search in C++", "Write binary search in C"),
    ("MISS", "Convert 100 degrees Celsius to degrees Fahrenheit", "Convert 100 degrees Fahrenheit to degrees Celsius"),
    ("MISS", "Convert Python code to Rust", "Convert Rust code to Python"),
    ("MISS", "Who is Dr. Smith?", "Who is Dr. Jones?"),
    ("MISS", "Installing Python on Linux", "Uninstalling Python on Linux"),
    ("MISS", "Calculate 10-5", "Calculate 10+5"),
]


def main() -> int:
    settings = Settings()
    emb = OnnxEmbedder(settings.embedding_model, settings.embedding_dim, cache_dir=str(ROOT / ".cache" / "fastembed"))
    probe = load_router_probe(expected_model=settings.embedding_model, expected_dim=settings.embedding_dim)
    centroids = emb.warmup() if emb.is_ready else None

    print(f"Model: {settings.embedding_model} | Probe loaded: {probe is not None} | "
          f"complexity_thr={settings.complexity_threshold} | similarity_thr={settings.similarity_threshold}")

    # 1. Routing Eval (Full Probe Mode)
    t0 = time.perf_counter()
    fp = fn = tp = tn = 0
    misses: list[str] = []
    for exp, prompt, sys_prompt, turns in EVAL_ROUTING:
        vec = emb.embed_batch([_normalize_key(slice_for_embed(prompt))])[0] if emb.is_ready else None
        res = score_prompt_complexity(
            prompt,
            settings.complexity_threshold,
            vector=vec,
            centroids=centroids,
            probe=probe,
            system_prompt=sys_prompt,
            turn_count=turns,
        )
        got = "CLOUD" if res.tier is RouteTier.CLOUD_FRONTIER else "LOCAL"
        if exp == "CLOUD" and got == "CLOUD":
            tp += 1
        elif exp == "LOCAL" and got == "LOCAL":
            tn += 1
        elif exp == "LOCAL" and got == "CLOUD":
            fp += 1
            misses.append(f"  FP (Easy->Cloud) score={res.score:.3f} {res.breakdown.model_dump()} | {prompt[:70]}")
        else:
            fn += 1
            misses.append(f"  FN (Hard->Local) score={res.score:.3f} {res.breakdown.model_dump()} | {prompt[:70]}")
    routing_ms = (time.perf_counter() - t0) * 1000.0
    total_r = len(EVAL_ROUTING)
    acc = (tp + tn) / total_r
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    print(f"\n=== ROUTING EVAL ({total_r} held-out prompts, {routing_ms / total_r:.2f}ms/prompt) ===")
    print(f"Accuracy: {tp + tn}/{total_r} ({acc * 100:.1f}%) | Precision: {prec * 100:.1f}% | Recall: {rec * 100:.1f}% | F1: {f1 * 100:.1f}%")
    print(f"Easy->Cloud FP: {fp} | Hard->Local FN: {fn}")
    for m in misses:
        print(m)

    # 2. Lexical Fallback Eval (vector=None)
    lex_ok = 0
    for exp, prompt, sys_prompt, turns in EVAL_ROUTING:
        res = score_prompt_complexity(
            prompt, settings.complexity_threshold, system_prompt=sys_prompt, turn_count=turns
        )
        got = "CLOUD" if res.tier is RouteTier.CLOUD_FRONTIER else "LOCAL"
        if got == exp:
            lex_ok += 1
    print(f"Lexical-only fallback accuracy (ONNX offline): {lex_ok}/{total_r} ({lex_ok / total_r * 100:.1f}%)")

    # 3. Semantic Cache Eval (Real embeddings + guardrails + asymmetric tier reuse)
    hit_ok = hit_total = trap_blocked = trap_total = 0
    cache_issues: list[str] = []
    for exp, cached_p, new_p in EVAL_CACHE:
        v1, v2 = emb.embed_batch([_normalize_key(slice_for_embed(cached_p)), _normalize_key(slice_for_embed(new_p))])
        a1, a2 = np.frombuffer(v1, dtype=np.float32), np.frombuffer(v2, dtype=np.float32)
        sim = float(np.dot(a1, a2) / max(1e-9, float(np.linalg.norm(a1) * np.linalg.norm(a2))))
        guard = passes_guardrails(new_p, cached_p)
        # Asymmetric tier check: CLOUD cached entry can serve LOCAL or CLOUD; LOCAL only serves LOCAL
        t_cached = score_prompt_complexity(cached_p, settings.complexity_threshold, vector=v1, centroids=centroids, probe=probe).tier
        t_new = score_prompt_complexity(new_p, settings.complexity_threshold, vector=v2, centroids=centroids, probe=probe).tier
        tier_ok = (t_cached is RouteTier.CLOUD_FRONTIER) or (t_new is RouteTier.LOCAL_SMALL)
        is_hit = (sim >= settings.similarity_threshold) and guard and tier_ok

        if exp == "HIT":
            hit_total += 1
            if is_hit:
                hit_ok += 1
            else:
                cache_issues.append(f"  MISS_PARAPHRASE sim={sim:.4f} guard={guard} tier_ok={tier_ok} | {cached_p[:38]} <-> {new_p[:38]}")
        else:
            trap_total += 1
            if not is_hit:
                trap_blocked += 1
            else:
                cache_issues.append(f"  FALSE_HIT_TRAP  sim={sim:.4f} guard={guard} | {cached_p[:38]} <-> {new_p[:38]}")

    print(f"\n=== SEMANTIC CACHE EVAL ({len(EVAL_CACHE)} held-out pairs) ===")
    print(f"Paraphrase Recall (Hits):     {hit_ok}/{hit_total} ({hit_ok / hit_total * 100:.1f}%)")
    print(f"Trap Prevention (No FalseHit):{trap_blocked}/{trap_total} ({trap_blocked / trap_total * 100:.1f}%)")
    for issue in cache_issues:
        print(issue)

    ok = (acc >= 0.90) and (hit_ok / hit_total >= 0.90) and (trap_blocked == trap_total)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
