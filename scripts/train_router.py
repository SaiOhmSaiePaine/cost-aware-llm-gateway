"""Offline trainer for the calibrated pure-numpy routing logistic probe.

Uses 5-fold stratified cross-validation over L2 regularization strengths on a
balanced, domain-diverse training corpus (strictly disjoint from the held-out
evaluation benchmark in `benchmarks/eval_routing_cache.py`).

Run:
    ./.venv/bin/python scripts/train_router.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cache.embedder import OnnxEmbedder, _normalize_key
from src.routing.classifier import extract_structural_features

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
OUT_PATH = ROOT / "src" / "routing" / "router_weights.json"

# Training corpus: (label: 0=LOCAL, 1=CLOUD, prompt, system_prompt, turn_count)
# Deliberately disjoint from benchmarks/eval_routing_cache.py.
TRAIN_DATA: list[tuple[int, str, str, int]] = [
    # --- LOCAL (0): Greetings, chit-chat, casual ---
    (0, "Hi there!", "", 1),
    (0, "Good morning, how is your day going?", "", 1),
    (0, "Hey, can you help me with a quick question?", "", 1),
    (0, "Thanks a lot for your help!", "", 1),
    (0, "Tell me a short dad joke about coffee.", "", 1),
    (0, "Give me a quick fun riddle for kids.", "", 1),
    (0, "Say happy anniversary in a warm two-sentence message.", "", 1),
    (0, "Draft a brief out-of-office reply for next Monday.", "", 1),
    (0, "Write a short thank-you note to my neighbor for watering my plants.", "", 1),
    (0, "Make this sentence sound friendlier: Send me the file by Friday.", "", 1),
    (0, "Rewrite this email to be more polite: You missed our meeting again.", "", 1),
    (0, "Fix spelling and grammar: She dont like eating vegtables at diner.", "", 1),
    (0, "Proofread this short text message for typos: Running 10 min late sory!", "", 1),
    (0, "Rephrase this in simpler words: The committee deferred the adjudication.", "", 1),
    (0, "Turn these notes into three short bullet points: Met Sam, booked flights, confirmed hotel.", "", 1),
    # --- LOCAL (0): World facts, geography, history, trivia ---
    (0, "What is the capital city of France?", "", 1),
    (0, "Which continent is Brazil located in?", "", 1),
    (0, "What is the largest ocean on Earth?", "", 1),
    (0, "Who wrote Pride and Prejudice?", "", 1),
    (0, "In what year did humans first land on the Moon?", "", 1),
    (0, "How many planets are in our solar system?", "", 1),
    (0, "What currency is used in South Korea?", "", 1),
    (0, "What is the tallest mountain in Africa?", "", 1),
    (0, "What language is spoken in Austria?", "", 1),
    (0, "Who invented the telephone?", "", 1),
    (0, "What is the chemical symbol for gold?", "", 1),
    (0, "How many days are in a leap year?", "", 1),
    (0, "What is the boiling point of water in Celsius?", "", 1),
    (0, "What animal is the fastest land mammal?", "", 1),
    (0, "Explain to a 10-year-old why leaves change color in autumn.", "", 1),
    (0, "How do bees make honey? Keep it brief.", "", 1),
    (0, "What does the idiom 'break a leg' mean?", "", 1),
    (0, "Give a synonym for the word 'ubiquitous'.", "", 1),
    # --- LOCAL (0): Everyday conversions, recipes, lifestyle, recommendations ---
    (0, "How many ounces are in a pound?", "", 1),
    (0, "Convert 5 kilometers to miles.", "", 1),
    (0, "How many cups are in a quart?", "", 1),
    (0, "What is 15 percent of 80?", "", 1),
    (0, "Give me a simple recipe for scrambled eggs.", "", 1),
    (0, "How long should I roast broccoli in the oven?", "", 1),
    (0, "List five quick breakfast ideas with oats.", "", 1),
    (0, "Suggest four weekend hobbies I can start at home.", "", 1),
    (0, "Recommend three classic comedy movies from the 1990s.", "", 1),
    (0, "Give me five birthday gift ideas for a coffee lover.", "", 1),
    (0, "What should I pack for a three-day beach trip?", "", 1),
    (0, "How do I remove a red wine stain from a white shirt?", "", 1),
    (0, "What are common mild symptoms of seasonal allergies?", "", 1),
    (0, "What is a good stretching routine after a short jog?", "", 1),
    (0, "What time zone is Sydney, Australia in?", "", 1),
    (0, "What is the weather generally like in Paris during October?", "", 1),
    # --- LOCAL (0): Simple human-language translations & short summaries ---
    (0, "Translate 'thank you very much' into French.", "", 1),
    (0, "How do you say 'where is the train station' in German?", "", 1),
    (0, "Translate 'see you tomorrow' into Japanese.", "", 1),
    (0, "Translate 'happy new year' into Italian.", "", 1),
    (0, "Summarize this paragraph in two sentences: Our cafe will open at 7am starting June and offer seasonal pastries alongside locally roasted espresso blends.", "", 1),
    (0, "Summarize the main points of this meeting update in bullet points: We hired two designers, finished the homepage mockup, and scheduled launch for Tuesday.", "", 1),
    (0, "Give me a brief summary of the plot of Romeo and Juliet.", "", 1),
    (0, "Give a one-sentence overview of how solar panels generate electricity.", "", 1),
    (0, "Compare cats and dogs as apartment pets briefly.", "", 1),
    (0, "What is the difference between weather and climate in simple terms?", "", 1),
    (0, "What is the difference between espresso and drip coffee?", "", 1),
    (0, "Compare the architecture of Gothic and Romanesque churches in three sentences.", "", 1),
    (0, "Hello {first_name}, welcome to our weekly newsletter!", "", 1),
    (0, "What branch of biology studies insects?", "", 1),
    (0, "Who starred in the movie The Matrix?", "", 1),
    # --- LOCAL (0): Simple TECH / CS trivia & basic definitions (crucial anti-FP set!) ---
    (0, "What does HTML stand for?", "", 1),
    (0, "What does HTTP stand for?", "", 1),
    (0, "What does CPU stand for?", "", 1),
    (0, "What does URL stand for?", "", 1),
    (0, "What does SQL stand for?", "", 1),
    (0, "What is an HTTP 500 status code in one sentence?", "", 1),
    (0, "What is an HTTP 403 error?", "", 1),
    (0, "What is the default port for SSH?", "", 1),
    (0, "What is the default port for HTTP?", "", 1),
    (0, "What is an IP address? Explain simply.", "", 1),
    (0, "What is a browser cookie in plain English?", "", 1),
    (0, "What is a VPN used for?", "", 1),
    (0, "What is Docker in two simple sentences?", "", 1),
    (0, "What is Kubernetes in plain English for a non-engineer?", "", 1),
    (0, "What is a database in simple terms?", "", 1),
    (0, "What is an SSL certificate?", "", 1),
    (0, "What is cloud computing? Keep it brief.", "", 1),
    (0, "Who invented the Linux operating system?", "", 1),
    (0, "Who created JavaScript?", "", 1),
    (0, "What year was Git first released?", "", 1),
    (0, "What is a pull request in GitHub?", "", 1),
    (0, "What is the difference between Wi-Fi and Bluetooth?", "", 1),
    (0, "What is the difference between SSD and HDD in simple terms?", "", 1),
    (0, "What is the difference between HTTP and HTTPS briefly?", "", 1),
    (0, "What is Markdown used for?", "", 1),
    (0, "What is a CSV file?", "", 1),
    (0, "What does REST mean in web APIs?", "", 1),
    (0, "What does open source software mean?", "", 1),
    (0, "List three popular programming languages used for web development.", "", 1),
    (0, "Summarize in one brief sentence why customer support tickets need priority tags.", "", 1),
    (0, "Format as bullet points two tips for writing a clear bug report title.", "", 1),
    (0, "Fix typos in this release note: We updated the login buttton color and improvd page load speed across mobil browsers yesterday afternoon for all active customers.", "", 1),
    # --- LOCAL (0): Long-but-simple text editing / summarizing / basic extraction ---
    (
        0,
        "Please fix typos and summarize this email in three bullet points: Hi team, I wanted to share a quick update about the office move next month. The new building has larger conference rooms, a brighter kitchen area, and bike storage in the basement. Packing boxes will arrive on Wednesday morning and everyone should label their monitors before Friday afternoon. Parking permits can be picked up at the front desk starting next Tuesday morning.",
        "",
        1,
    ),
    (
        0,
        "Rewrite this paragraph in a polite casual tone: We received your inquiry regarding the community garden schedule. Volunteers normally meet every Saturday morning at nine to water the raised beds, pull weeds, and harvest ripe tomatoes for the local food pantry. Anyone in the neighborhood is welcome to drop by with gloves and a sun hat.",
        "",
        1,
    ),
    (
        0,
        "Read this short announcement and tell me what day the museum reopens: The Riverside Natural History Museum has been completing routine floor polishing in the east wing since Monday. Visitors who purchased advance passes for this week can exchange them at the north lobby desk or redeem them any weekend this season. Normal gallery hours resume on Thursday at ten in the morning with free admission for students.",
        "",
        1,
    ),
    (
        0,
        "What city is mentioned in this travel note? Last autumn my cousin flew out of Denver early on a rainy Sunday, transferred briefly through Chicago, and spent five relaxing days walking along the canals, eating fresh pastries, and visiting small art galleries before heading home.",
        "",
        1,
    ),
    (
        0,
        "List the three snacks mentioned here: For Saturday's road trip we packed roasted almonds in reusable jars, sliced honeycrisp apples with lemon juice so they stay crisp, and dark chocolate pretzels in the cooler bag behind the passenger seat.",
        "",
        1,
    ),
    (
        0,
        "Who organized the charity bake sale according to this message? Hello neighbors, thanks to everyone who donated brownies and sourdough loaves over the weekend. Maria Lopez coordinated the entire table setup, tracked donations at the park entrance, and delivered the proceeds to the local animal shelter Monday morning.",
        "",
        1,
    ),
    (
        0,
        "Translate this short paragraph into Spanish: Good afternoon everyone, our neighborhood library is hosting a family reading hour this Saturday from two to four in the afternoon. Children of all ages are welcome to listen to stories, borrow picture books, and enjoy warm apple cider in the courtyard.",
        "",
        1,
    ),
    (
        0,
        "Make this message shorter and friendlier: I am writing to follow up regarding the lunch reservation we discussed earlier this week. Please let me know by tomorrow noon whether four seats near the patio still work for your schedule so I can confirm with the restaurant host.",
        "",
        1,
    ),
    # --- LOCAL (0): Benign long assistant system prompts & >180-word simple reading/editing ---
    (
        0,
        "Hello, can you recommend a cozy cafe snack?",
        "You are a warm, polite, and helpful everyday assistant for our community portal. Always speak clearly in friendly plain language, greet visitors kindly, avoid jargon, keep answers concise, and never make up dates or locations when answering general lifestyle questions.",
        1,
    ),
    (
        0,
        "What is the capital of Portugal?",
        "You are a helpful general knowledge assistant built to answer quick everyday trivia questions for students and families. Keep responses accurate, brief, respectful, and easy to read for learners of all ages without unnecessary technical jargon.",
        1,
    ),
    (
        0,
        "Write a polite email to express my thanks briefly for the birthday gift.",
        "",
        1,
    ),
    (
        0,
        "How do cats react to catnip?",
        "",
        1,
    ),
    (
        0,
        "Select apples, bananas, and cherries from a grocery list and sort them alphabetically.",
        "",
        1,
    ),
    (
        0,
        "Read this neighborhood newsletter excerpt and tell me what day the farmers market starts: Welcome back to the Maplewood spring bulletin! Over the past month our volunteers repainted the gazebo near the duck pond, repaired four wooden benches along the west trail, and planted fresh marigolds beside the main bulletin board. Starting this May, local growers from three nearby counties will bring fresh strawberries, sourdough loaves, wildflower honey, cut sunflowers, and handmade goat cheese every Saturday morning from eight until one in the afternoon behind the old firehouse. Residents who plan to bike over can use the newly installed racks beside the library entrance, and families bringing dogs are kindly reminded to keep pets on a short leash near food stalls. If heavy rain forces a cancellation, organizers will post a short update on the community notice board by seven in the morning so nobody makes an unnecessary trip.",
        "",
        1,
    ),
    (
        0,
        "Fix typos and shorten this 2-paragraph trip recap into three casual bullets: Last weekend our family drove up to Lake Crescent after work on Friday and checked into a small cedar cabin near the eastern shore. The drive took slightly longer than expected because of road paving near the tunnel, so we grabbed warm soup at the diner in town before unpacking our bags and lighting a fire in the wood stove. Saturday morning cleared up beautifully with crisp blue skies, so we rented two kayaks at the marina, paddled across the calm cove for about an hour, ate turkey sandwiches on the dock, and spotted two bald eagles perched in the tall fir trees above the boathouse before heading back Sunday afternoon.",
        "",
        1,
    ),

    # --- CLOUD (1): Short-but-hard, C++/C#, & code-fenced prompts ---
    (1, "Write a lock-free queue in C++ using atomics.", "", 1),
    (1, "Optimize this C++ matrix multiplication loop for CPU cache locality.", "", 1),
    (1, "Implement an async gRPC interceptor in C# with structured logging and cancellation tokens.", "", 1),
    (1, "Prove sqrt(3) is irrational.", "", 1),
    (1, "Invert a binary tree in Rust.", "", 1),
    (1, "Debug this:\n```python\ndef f(x): return x / 0\n```", "", 1),
    (1, "Fix this race condition:\n```go\ngo func() { count++ }()\n```", "", 1),
    (1, "Optimize this SQL:\n```sql\nSELECT * FROM logs WHERE LOWER(host) = 'api'\n```", "", 1),
    (1, "Review this snippet:\n```ts\nconst res = await items.map(async x => fetch(x))\n```", "", 1),
    (1, "Explain tail-call optimization in compilers.", "", 1),
    (1, "Derive Euler's identity from Taylor series.", "", 1),
    (1, "Explain recursion in detail with call-stack memory frames.", "", 1),
    (1, "Explain Paxos consensus protocol in detail.", "", 1),
    (1, "Fix a segfault in C pointer arithmetic.", "", 1),
    (1, "Write a regex for IPv4 addresses.", "", 1),

    # --- CLOUD (1): Coding & algorithms across languages ---
    (1, "Write a Python function to merge two sorted linked lists in-place.", "", 1),
    (1, "Implement a thread-safe LRU cache in Go with O(1) get and put.", "", 1),
    (1, "Write a TypeScript generic debounce utility with cancel and flush methods.", "", 1),
    (1, "Build a recursive descent parser for arithmetic expressions with parentheses in Python.", "", 1),
    (1, "Implement Dijkstra's shortest path algorithm using a min-heap in C++.", "", 1),
    (1, "Write a Rust iterator adapter that yields sliding windows over a stream without reallocating.", "", 1),
    (1, "Write a Bash script that watches a directory and compresses log files older than 7 days.", "", 1),
    (1, "Write a Python script to fetch paginated JSON from a REST API with exponential backoff retries.", "", 1),
    (1, "Implement a Trie data structure in Java with prefix search and deletion.", "", 1),
    (1, "Write a custom React hook for infinite scrolling with IntersectionObserver and error recovery.", "", 1),
    (1, "Build a FastAPI dependency that verifies JWT RS256 signatures and enforces role-based access.", "", 1),
    (1, "Write a regex pattern to extract ISO-8601 timestamps with optional timezone offsets and explain each capture group.", "", 1),
    (1, "Create a multi-stage Dockerfile for a Go microservice that produces a minimal distroless image.", "", 1),
    (1, "Write unit tests with pytest and async mocks for a retryable HTTP client.", "", 1),
    (1, "Implement a lock-free ring buffer in C++ using std::atomic memory ordering.", "", 1),
    (1, "Write a Python generator to stream and aggregate a 20GB NDJSON file using bounded memory.", "", 1),
    (1, "Implement topological sort with cycle detection for a directed dependency graph.", "", 1),
    (1, "Write a CSS Grid and container-query layout for a responsive dashboard sidebar with sticky headers.", "", 1),
    # --- CLOUD (1): Debugging, troubleshooting, code review, refactoring ---
    (1, "Debug why this async Python worker deadlocks under load:\n```python\nasync def run(lock):\n    await lock.acquire()\n    await work()\n```", "", 1),
    (1, "My Node.js service leaks 200MB of heap per hour under steady traffic. Walk through how to profile and isolate the root cause.", "", 1),
    (1, "Why does my PostgreSQL transaction hit a serialization failure under concurrent updates and how should I handle it?", "", 1),
    (1, "Fix this subtle bug: my binary search loops forever when target is larger than every element.", "", 1),
    (1, "My nginx reverse proxy returns 502 Bad Gateway intermittently under spikes. How do I diagnose upstream timeouts and keepalive mismatches?", "", 1),
    (1, "Explain why my React component re-renders infinitely when fetching data inside useEffect and fix it.", "", 1),
    (1, "My Go HTTP server panics with concurrent map read and map write. Show how to fix it with minimal contention.", "", 1),
    (1, "Refactor this monolithic order-processing function into testable pure domain logic with proper error handling.", "", 1),
    (1, "Analyze this Python traceback showing RecursionError in custom __getattr__ and explain the fix.", "", 1),
    (1, "Why is my GitHub Actions build failing with exit code 137 during webpack bundling and how do I fix memory limits?", "", 1),
    (1, "Debug a segmentation fault in C when freeing a doubly linked list node during traversal.", "", 1),
    (1, "How do I resolve a git rebase conflict across 12 commits without losing an earlier hotfix?", "", 1),
    # --- CLOUD (1): Code translation & technical summarization traps (anti-FN set!) ---
    (1, "Translate this Java CompletableFuture pipeline into idiomatic Python asyncio with structured concurrency.", "", 1),
    (1, "Translate this pandas groupby aggregation into an equivalent PostgreSQL window-function query.", "", 1),
    (1, "Convert this callback-heavy JavaScript module into typed TypeScript async/await code with error boundaries.", "", 1),
    (1, "Summarize the root cause of this distributed deadlock and propose a two-phase mitigation plan.", "", 1),
    (1, "Summarize the security vulnerabilities in this OAuth2 PKCE flow and write the patched token exchange code.", "", 1),
    (1, "Briefly explain the proof of the CAP theorem and its implications for Raft consensus.", "", 1),
    # --- CLOUD (1): SQL, databases, system design, infra, security ---
    (1, "Write a SQL query using CTEs and window functions to compute 7-day rolling retention per signup cohort.", "", 1),
    (1, "Optimize: SELECT u.id, COUNT(o.id) FROM analytics.users u LEFT JOIN analytics.orders o ON u.id = o.user_id WHERE o.created_at >= NOW() - INTERVAL '30 days' GROUP BY u.id", "", 1),
    (1, "Design a globally distributed URL shortener handling 100k writes/sec with custom aliases and analytics.", "", 1),
    (1, "Architect a fault-tolerant payment ledger with idempotency keys, double-entry accounting, and reconciliation.", "", 1),
    (1, "Design a multi-region Kafka event pipeline with exactly-once semantics and dead-letter replay.", "", 1),
    (1, "Compare B-Tree vs LSM-Tree storage engines across write amplification, range scans, and compaction tail latency.", "", 1),
    (1, "Explain how to migrate a 500M-row Postgres table to a new primary key column with zero downtime.", "", 1),
    (1, "How do I harden a Kubernetes cluster against container escape, SSRF, and lateral movement?", "", 1),
    (1, "Design a sliding-window rate limiter in Redis using Lua scripts to avoid race conditions.", "", 1),
    (1, "Analyze the trade-offs between optimistic concurrency control and pessimistic row locking in high-contention inventory systems.", "", 1),
    (1, "Design a CI/CD canary rollout pipeline with automated Prometheus SLO rollback gates.", "", 1),
    (1, "Explain how TLS 1.3 handshake reduces latency compared to TLS 1.2 and protects against downgrade attacks.", "", 1),
    # --- CLOUD (1): Math, proofs, ML/stats, logic puzzles ---
    (1, "Prove by mathematical induction that the sum of the first n odd integers equals n^2.", "", 1),
    (1, "Solve the differential equation dy/dx + 2y = e^(-x) with initial condition y(0) = 3.", "", 1),
    (1, "Compute the eigenvalues and eigenvectors of the matrix [[4, 1], [2, 3]] step by step.", "", 1),
    (1, "Derive the gradient of cross-entropy loss with respect to softmax logits.", "", 1),
    (1, "Explain Bayes' theorem and solve: a test has 99% sensitivity, 95% specificity, and 1% disease prevalence. What is P(disease | positive)?", "", 1),
    (1, "Prove that there are infinitely many prime numbers using Euclid's method.", "", 1),
    (1, "A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. Solve algebraically and show why $0.10 is wrong.", "", 1),
    (1, "You have 8 identical-looking balls and one is slightly heavier. Using a balance scale only twice, how do you guarantee finding the heavy ball?", "", 1),
    (1, "Three boxes are labeled Apples, Oranges, and Mixed, and every label is wrong. How can you determine all three labels by drawing just one fruit?", "", 1),
    (1, "A snail climbs 3 meters up a 10-meter well each day and slips 2 meters each night. On which day does it reach the top? Explain carefully.", "", 1),
    (1, "Two cyclists start 120 km apart riding toward each other at 20 km/h and 40 km/h while a fly flies back and forth at 60 km/h. How far does the fly travel?", "", 1),
    (1, "Explain why attention scaling divides by sqrt(d_k) using variance analysis of dot products.", "", 1),
    (1, "Derive the time complexity recurrence T(n) = 2T(n/2) + n log n using the Master Theorem or recursion tree.", "", 1),
    # --- CLOUD (1): Hard NON-CS reasoning: strategy, finance, legal, policy, scientific, constrained writing ---
    (1, "Develop a 12-month go-to-market strategy for an enterprise cybersecurity startup entering regulated healthcare.", "", 1),
    (1, "Build a unit economics sensitivity analysis for a marketplace with 15% take rate, $45 CAC, and 18-month payback target.", "", 1),
    (1, "Draft a software indemnification and limitation-of-liability clause balancing vendor caps against IP infringement carve-outs.", "", 1),
    (1, "Analyze the macroeconomic trade-offs of central bank quantitative tightening during high fiscal deficits.", "", 1),
    (1, "Critique this policy proposal for unintended second-order incentives and design measurable KPIs to evaluate it.", "", 1),
    (1, "Compare mRNA vaccine lipid nanoparticle delivery mechanisms against viral vectors in terms of immunogenicity and cold-chain constraints.", "", 1),
    (1, "Write a structured failure mode and effects analysis (FMEA) for an autonomous warehouse robot fleet.", "", 1),
    (1, "Draft a comprehensive GDPR data processing addendum checklist for a SaaS vendor using sub-processors in the US.", "", 1),
    (1, "Write a 12-line poem about black holes where every line is strictly 10 syllables, uses an AABB rhyme scheme, and never uses the letter 'e'.", "", 1),
    (1, "Write a short story from two unreliable narrators whose timelines contradict on three hidden clues revealed only at the end.", "", 1),
    (1, "Evaluate the ethical and regulatory risks of deploying automated credit-scoring models using alternative behavioral data.", "", 1),
    (1, "Create a step-by-step crisis communications playbook for a fintech company discovering a 48-hour customer data breach.", "", 1),
    (1, "Design a clinical trial randomization protocol that controls for age stratification and prevents allocation bias.", "", 1),
    (1, "Analyze how tariff pass-through affects vertically integrated automotive supply chains versus asset-light importers.", "", 1),
    (1, "Reconstruct the chain of causal factors behind the 2008 subprime mortgage contagion across CDO tranches and repo markets.", "", 1),
    # --- CLOUD (1): System-prompt & multi-turn driven complexity ---
    (
        1,
        "Process this customer payload and output the decision.",
        "You are a principal fraud-risk architect. Analyze transaction anomalies, check velocity rules, and return strictly valid JSON matching our 12-field schema with deterministic risk scores and audit justifications.",
        1,
    ),
    (
        1,
        "Review the snippet above and give your verdict.",
        "You are a staff security auditor specializing in Rust memory safety and cryptography. Identify subtle UB, timing side-channels, and provide patched code.",
        3,
    ),
    (
        1,
        "Now extend that design to support active-active multi-region failover with bounded staleness.",
        "You are a distributed systems staff engineer.",
        4,
    ),
    (
        1,
        "Analyze this input.",
        "You are a principal distributed systems architect. Strictly validate every invariant, identify Byzantine edge cases, and emit a strictly valid JSON schema report.",
        1,
    ),
    (
        1,
        "Evaluate the request below.",
        "You are a staff security auditor. Produce a formal threat model covering SSRF, auth bypass, and SQL injection in strictly valid JSON.",
        1,
    ),
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic_l2(X: np.ndarray, y: np.ndarray, reg_lambda: float, max_iter: int = 50) -> tuple[np.ndarray, float]:
    """Exact L2-regularized logistic regression via damped Newton-Raphson (IRLS) in pure numpy."""
    n, d = X.shape
    # Augment with unpenalized intercept column at the end
    Xa = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    w = np.zeros(d + 1, dtype=np.float64)
    # Regularize structural weights slightly stronger than 384-d unit embedding so single heuristics don't dominate.
    reg_diag = np.full(d + 1, reg_lambda, dtype=np.float64)
    reg_diag[EMBED_DIM:d] = reg_lambda * 2.5
    reg_diag[-1] = 0.0  # never penalize bias
    reg = np.diag(reg_diag)

    for _ in range(max_iter):
        p = _sigmoid(Xa @ w)
        grad = Xa.T @ (p - y) + reg @ w
        weights = np.clip(p * (1.0 - p), 1e-6, None)
        H = (Xa.T * weights) @ Xa + reg + np.eye(d + 1) * 1e-8
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.linalg.norm(step)) < 1e-7:
            break

    return w[:-1].astype(np.float32), float(w[-1])


def stratified_kfold_indices(y: np.ndarray, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    pos = rng.permutation(np.where(y == 1)[0])
    neg = rng.permutation(np.where(y == 0)[0])
    pos_folds = np.array_split(pos, k)
    neg_folds = np.array_split(neg, k)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        val = np.concatenate([pos_folds[i], neg_folds[i]])
        trn = np.concatenate([f for j, f in enumerate(pos_folds) if j != i] + [f for j, f in enumerate(neg_folds) if j != i])
        splits.append((trn, val))
    return splits


def build_feature_matrix(emb: OnnxEmbedder, rows: list[tuple[int, str, str, int]]) -> tuple[np.ndarray, np.ndarray]:
    texts = [_normalize_key(p) for _, p, _, _ in rows]
    vecs = emb.embed_batch(texts)
    X_rows: list[np.ndarray] = []
    y_vals: list[float] = []
    for (label, prompt, sys_prompt, turns), vec_bytes in zip(rows, vecs, strict=True):
        v = np.frombuffer(vec_bytes, dtype=np.float32).astype(np.float64)
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        sf = np.asarray(extract_structural_features(prompt, sys_prompt, turns), dtype=np.float64)
        X_rows.append(np.concatenate([v, sf]))
        y_vals.append(float(label))
    return np.vstack(X_rows), np.asarray(y_vals, dtype=np.float64)


def main() -> None:
    emb = OnnxEmbedder(MODEL_NAME, EMBED_DIM, cache_dir=str(ROOT / ".cache" / "fastembed"))
    if not emb.is_ready:
        raise SystemExit("Embedding model not cached in .cache/fastembed; cannot train probe.")

    X, y = build_feature_matrix(emb, TRAIN_DATA)
    print(f"Training matrix: {X.shape[0]} samples ({int(y.sum())} CLOUD, {int((1 - y).sum())} LOCAL), {X.shape[1]} features")

    splits = stratified_kfold_indices(y, k=5, seed=42)
    best_lambda = 1.0
    best_logloss = float("inf")

    for lam in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        accs, losses = [], []
        for trn, val in splits:
            w, b = fit_logistic_l2(X[trn], y[trn], lam)
            probs = _sigmoid(X[val] @ w + b)
            accs.append(float(((probs >= 0.5) == y[val]).mean()))
            eps = 1e-7
            ll = -float(np.mean(y[val] * np.log(probs + eps) + (1 - y[val]) * np.log(1 - probs + eps)))
            losses.append(ll)
        mean_acc, mean_ll = float(np.mean(accs)), float(np.mean(losses))
        print(f"  lambda={lam:5.2f} -> 5-fold CV acc={mean_acc*100:5.1f}%, logloss={mean_ll:.4f}")
        if mean_ll < best_logloss:
            best_logloss = mean_ll
            best_lambda = lam

    print(f"\nSelected lambda={best_lambda} (CV logloss={best_logloss:.4f})")
    w_full, b_full = fit_logistic_l2(X, y, best_lambda)
    w_emb = w_full[:EMBED_DIM]
    w_struct = w_full[EMBED_DIM:]
    print("Learned structural weights [fence, code, reasoning, simple, volume, context]:", [round(float(x), 3) for x in w_struct])
    print("Learned bias:", round(b_full, 4))

    payload = {
        "model_name": MODEL_NAME,
        "embedding_dim": EMBED_DIM,
        "struct_feature_names": ["has_code_fence", "code_syntax", "reasoning_intent", "simple_intent", "volume", "context_complexity"],
        "w_emb": [round(float(x), 6) for x in w_emb],
        "w_struct": [round(float(x), 6) for x in w_struct],
        "bias": round(float(b_full), 6),
        "cv_lambda": best_lambda,
        "train_samples": int(X.shape[0]),
    }
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote calibrated weights to {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
