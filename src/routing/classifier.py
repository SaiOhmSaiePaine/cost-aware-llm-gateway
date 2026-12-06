"""Calibrated hybrid embedding + structural prompt complexity scorer, P(cloud) in [0.0, 1.0], <0.1ms."""
import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from pydantic import BaseModel

logger = logging.getLogger(__name__)
SemanticCentroids = tuple[np.ndarray, np.ndarray]

_DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("router_weights.json")
_MAX_SCAN_CHARS = 4096
_SCAN_HEAD_CHARS = 1536
_SCAN_TAIL_CHARS = 2560

REASONING_KEYWORDS: frozenset[str] = frozenset({
    "prove", "proof", "derive", "derivation", "analyze", "trade-off", "tradeoff",
    "architecture", "architect", "concurrency", "thread-safe", "deadlock",
    "edge case", "edge-case", "root cause", "debug", "diagnose", "troubleshoot",
    "difference between", "compare", "optimize", "evaluate",
    "infinite loop", "memory leak", "race condition", "time complexity",
    "space complexity", "big-o", "algorithm", "binary search",
    "dynamic programming", "recursion", "distributed", "scalability",
    "fault-tolerant", "microservice", "rate limiter", "load balancer", "consensus",
    "b-tree", "lsm", "integral", "derivative", "eigenvalue", "differential",
    "theorem", "probability", "stack trace", "traceback", "segmentation fault",
    "segfault", "nullpointerexception", "sql injection", "vulnerability",
    "step by step", "step-by-step", "show steps", "show your work",
    "logical fallacies", "counterargument", "business plan", "valuation model",
    "discounted cash flow", "go-to-market", "nda", "indemnification",
    "threat model", "zero downtime", "iambic pentameter", "mathematically",
    "self-attention", "sequential scan", "multi-tenant",
})

# Case-sensitive code declarations & camelCase framework hooks (avoids English false positives).
_CODE_DECL_RE = re.compile(
    r"\b(?:def|fn|pub\s+fn|impl|struct|async\s+def|async\s+fn|async\s+function|"
    r"interface|typedef|constexpr|lambda|useEffect|useState|useMemo|useCallback|useRef)\b|=>|::|#!/"
)
# Case-insensitive runtime crashes & infra/build tokens.
_CODE_ERROR_RE = re.compile(
    r"\b(?:traceback|nullpointerexception|segmentation\s+fault|segfault|"
    r"crashloopbackoff|oomkilled|stackoverflowerror|recursionerror|typeerror|"
    r"syntaxerror|referenceerror|keyerror|valueerror|kubectl|dockerfile)\b"
    r"|\bexit\s+code\s+\d+\b",
    re.IGNORECASE,
)
_AMBIGUOUS_CODE_RE = re.compile(r"\b(?:class|import)\s+[A-Za-z_]")
# Linear-time SQL detector (no DOTALL/.+?) requiring explicit FROM or SQL assignment to avoid English prose.
_SQL_QUERY_RE = re.compile(
    r"\b(?:"
    r"select\s+(?:\*|[\w.]+\s*,\s*[\w.]+|\w+\([^()\n]{0,40}\))\s+from\s+[\w.]+"
    r"|select\s+[\w.*]+\s+from\s+[\w.]+\s+(?:as\s+\w+\s+)?(?:where|(?:inner|left|right|full|cross)\s+join|join|group\s+by|order\s+by|limit)\b"
    r"|create\s+table\b|alter\s+table\b|insert\s+into\b|update\s+[\w.]+\s+set\s+\w+\s*="
    r")",
    re.IGNORECASE,
)
_CODE_TASK_RE = re.compile(
    r"\b(?:write|implement|create|build|refactor|fix|debug|optimize|convert|translate|design|review)\b"
    r"[^.!?\n]{0,50}\b(?:function|method|class|script|algorithm|query|regex|endpoint|"
    r"middleware|api|component|hook|pipeline|dockerfile|schema|parser|compiler|"
    r"worker|code|bug|mutex|lock|iterator|generator|unit\s+tests?|integration\s+tests?|"
    r"binary\s+search|linked\s+list|lru\s+cache|hash\s+map|binary\s+tree|quicksort|mergesort)\b",
    re.IGNORECASE,
)
# Uses (?<!\w)...(?!\w) so "c++" and "c#" match cleanly; avoids bare English words (go, express, swift, rust, react, shell).
_CODE_LANG_ACTION_RE = re.compile(
    r"\b(?:write|implement|create|build|refactor|fix|debug|optimize|convert|translate|run|deploy|profile)\b"
    r"[^.!?\n]{0,55}(?<!\w)(?:python|typescript|javascript|golang|in\s+go|in\s+rust|"
    r"c\+\+|c#|java|kotlin|in\s+swift|swiftui|sql|postgres|postgresql|mysql|redis|"
    r"useeffect|reactjs|react\s+(?:hook|component|state|app)|express\.js|expressjs|"
    r"fastapi|django|flask|docker|kubernetes|nginx|cors|jwt|asyncio|pytorch|regex|bash|shell\s+script)(?!\w)",
    re.IGNORECASE,
)
CODE_KEYWORDS: frozenset[str] = frozenset({
    "search function", "write a function", "implement", "refactor", "useeffect",
    "reactjs", "react hook", "react component", "react state", "typescript",
    "javascript", "golang", "in rust", "in go", "c++", "c#", "sql query",
    "regex", "dockerfile", "kubernetes", "fastapi", "pytorch", "asyncio",
    "leetcode", "linked list", "hash map", "lru cache", "binary tree",
    "quicksort", "mergesort", "cors error", "rest api", "jwt",
    "crashloopbackoff", "mutex", "postgres query",
})
SIMPLE_TASK_KEYWORDS: frozenset[str] = frozenset({
    "fix typo", "fix the typo", "grammar", "spelling", "proofread",
    "summarize", "summary", "translate", "rephrase", "format as",
    "bullet points", "polite", "casual", "in simple terms", "plain english",
    "in one sentence", "briefly",
})
_SYSTEM_COMPLEX_RE = re.compile(
    r"\b(?:json\s+schema|strictly\s+valid\s+json|threat\s+model|security\s+auditor|"
    r"staff\s+engineer|principal|architect|invariant|quorum|formal|deterministic|"
    r"step-by-step|must\s+follow|rust|typescript|python|sql)\b|```",
    re.IGNORECASE,
)


def _compile_word_re(keywords: frozenset[str]) -> re.Pattern[str]:
    alts = "|".join(re.escape(kw) for kw in sorted(keywords, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alts})(?=s?(?!\w))")


_REASONING_KW_RE = _compile_word_re(REASONING_KEYWORDS)
_CODE_KW_RE = _compile_word_re(CODE_KEYWORDS)
_SIMPLE_KW_RE = _compile_word_re(SIMPLE_TASK_KEYWORDS)

# Fallback prototypes when running a custom embedding model without pre-trained probe weights.
COMPLEX_PROTOTYPES: tuple[str, ...] = (
    "Write a function, method, script, or algorithm in Python, JavaScript, Rust, Go, Java, or C++",
    "Implement a data structure such as a tree, graph, hash table, heap, queue, or cache",
    "Debug this software error, stack trace, crash, exit code, segmentation fault, or memory leak",
    "Troubleshoot a backend server, reverse proxy, container crash, CORS error, or timeout",
    "Design a distributed system architecture with high scalability, replication, and fault tolerance",
    "Write an optimized SQL database query, schema migration, join, or index tuning",
    "Fix security vulnerabilities, authentication middleware, encryption, or injection attacks",
    "Solve this calculus integral, derivative, linear algebra matrix, or differential equation",
    "Prove this mathematical theorem, recurrence relation, probability, or logic word problem step by step",
    "Write a shell script, CLI automation, file processor, or regular expression pattern",
    "Configure cloud infrastructure, containers, orchestration, or continuous integration pipelines",
    "Build a frontend web component, state management hook, or REST API endpoint",
    "Develop a multi-step business strategy, financial valuation model, or macroeconomic analysis",
    "Draft a legal contract clause, NDA, compliance policy, or regulatory risk assessment",
    "Critique logical fallacies, construct a formal counterargument, or write under strict poetic meter and rhyme",
    "Write automated unit or integration tests with mocks, fixtures, and assertions",
)
SIMPLE_PROTOTYPES: tuple[str, ...] = (
    "Hello, how are you doing today?",
    "What is the capital city of a country or a basic world geography fact?",
    "Who won a historical event, painted a famous artwork, or wrote a novel?",
    "Translate this short phrase or everyday greeting into another language",
    "Summarize this short paragraph in bullet points or make it briefer",
    "Fix typos, spelling, grammar, or rewrite a sentence to sound polite or casual",
    "Draft a short thank-you note, birthday wish, or out-of-office reply",
    "Give me a kitchen recipe or step-by-step instructions to cook food at home",
    "How many cups, ounces, teaspoons, miles, or minutes are in an everyday measurement?",
    "Recommend a few popular movies, novels, songs, or vacation spots",
    "Explain a basic nature, plant, human organ, or animal fact in simple terms",
    "What time zone is a city in or what is the local weather forecast?",
    "List a few ideas for dinner, birthday gifts, or weekend hobbies",
    "What does a common tech acronym like HTTP, JSON, CSS, API, or DNS stand for?",
    "What is a basic computer or internet concept like a cookie, default port, or Git in one sentence?",
    "What is the everyday meaning of a common word, proverb, or simple comparison?",
)

# Fallback lexical & centroid parameters (aligned with calibrated 0.50 decision boundary).
_LEX_FENCE_WEIGHT = 0.45
_LEX_CODE_WEIGHT = 0.55
_LEX_REASONING_WEIGHT = 0.68
_LEX_CONTEXT_WEIGHT = 0.68
_LEX_VOLUME_WEIGHT = 0.15
SIMPLE_TASK_DISCOUNT = 0.25
SEMANTIC_SCALE = 2.5
SEMANTIC_CAP = 0.45
SEMANTIC_MARGIN_FLOOR = 0.02


@dataclass(frozen=True, slots=True)
class RouterProbe:
    """Calibrated pure-numpy logistic probe weights trained on embeddings + structural features."""

    model_name: str
    w_emb: np.ndarray
    w_struct: np.ndarray
    bias: float

    @property
    def embedding_dim(self) -> int:
        return int(self.w_emb.shape[0])


def load_router_probe(
    path: Path | None = None,
    *,
    expected_model: str | None = None,
    expected_dim: int | None = None,
) -> RouterProbe | None:
    """Load calibrated logistic probe weights from JSON; return None if missing or model-mismatched."""
    weights_path = path or _DEFAULT_WEIGHTS_PATH
    if not weights_path.is_file():
        logger.warning("router_probe_weights_missing", extra={"path": str(weights_path)})
        return None
    try:
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        model_name = str(data["model_name"])
        if expected_model and model_name != expected_model:
            logger.info(
                "router_probe_model_mismatch_fallback",
                extra={"probe_model": model_name, "active_model": expected_model},
            )
            return None
        w_emb = np.asarray(data["w_emb"], dtype=np.float32)
        w_struct = np.asarray(data["w_struct"], dtype=np.float32)
        if w_emb.ndim != 1 or w_emb.shape[0] == 0:
            return None
        if expected_dim is not None and w_emb.shape != (expected_dim,):
            return None
        if w_struct.shape != (6,):
            return None
        return RouterProbe(
            model_name=model_name,
            w_emb=w_emb,
            w_struct=w_struct,
            bias=float(data["bias"]),
        )
    except Exception as exc:
        logger.warning("router_probe_load_failed", extra={"error": str(exc)})
        return None


def _scan_slice(text: str) -> str:
    if len(text) <= _MAX_SCAN_CHARS:
        return text
    return f"{text[:_SCAN_HEAD_CHARS]}\n{text[-_SCAN_TAIL_CHARS:]}"


def extract_structural_features(
    prompt: str,
    system_prompt: str = "",
    turn_count: int = 1,
) -> tuple[float, float, float, float, float, float]:
    """Extract 6 bounded [0, 1] structural features: (fence, code, reasoning, simple, volume, context)."""
    sample = _scan_slice(prompt)
    text_lower = sample.lower()
    word_count = len(sample.split())

    has_code_fence = 1.0 if "```" in sample else 0.0

    syntax_hits = len(_CODE_DECL_RE.findall(sample)) + len(_CODE_ERROR_RE.findall(sample))
    if _SQL_QUERY_RE.search(sample):
        syntax_hits += 2
    task_hits = len(_CODE_TASK_RE.findall(sample)) + len(_CODE_LANG_ACTION_RE.findall(sample))
    code_kw_hits = len(set(_CODE_KW_RE.findall(text_lower)))
    if syntax_hits > 0 or task_hits > 0 or code_kw_hits > 0:
        syntax_hits += len(_AMBIGUOUS_CODE_RE.findall(sample))
    code_score = min(1.0, syntax_hits * 0.25 + task_hits * 0.45 + code_kw_hits * 0.30)

    reasoning_hits = len(set(_REASONING_KW_RE.findall(text_lower)))
    reasoning_score = min(1.0, reasoning_hits * 0.35)

    # Simple-task discount only applies when the prompt has no code and fewer than 2 hard reasoning signals.
    has_simple_cue = _SIMPLE_KW_RE.search(text_lower) is not None
    simple_score = 1.0 if (has_simple_cue and has_code_fence == 0.0 and code_score < 0.25 and reasoning_score < 0.60) else 0.0

    volume_score = min(1.0, math.log1p(word_count) / math.log1p(400.0))

    ctx_score = 0.0
    if system_prompt:
        sys_sample = _scan_slice(system_prompt)
        sys_words = len(sys_sample.split())
        sys_hits = len(_SYSTEM_COMPLEX_RE.findall(sys_sample))
        # Require explicit technical/schema constraint hits so benign long assistant personas stay LOCAL.
        if sys_hits >= 2 or (sys_hits == 1 and sys_words >= 35):
            ctx_score += 0.75
        elif sys_hits == 1:
            ctx_score += 0.40
    if turn_count >= 3:
        ctx_score += min(0.35, (turn_count - 2) * 0.15)
    ctx_score = min(1.0, ctx_score)

    return (has_code_fence, code_score, reasoning_score, simple_score, volume_score, ctx_score)


def _normalize_rows(vectors: Sequence[bytes]) -> np.ndarray:
    mat = np.vstack([np.frombuffer(v, dtype=np.float32) for v in vectors]).astype(np.float32, copy=True)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.divide(mat, norms, out=mat, where=norms > 0)


def _normalize_vec(vector: bytes, expected_dim: int) -> np.ndarray | None:
    if len(vector) != expected_dim * 4:
        return None
    vec = np.frombuffer(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if not (math.isfinite(norm) and norm > 0.0):
        return None
    return vec / norm


def build_semantic_centroids(
    complex_vectors: Sequence[bytes],
    simple_vectors: Sequence[bytes],
) -> SemanticCentroids:
    """Build normalized 384-d Complex and Simple anchor matrices for fallback max-margin routing."""
    return _normalize_rows(complex_vectors), _normalize_rows(simple_vectors)


def _semantic_margin_score(vector: bytes | None, centroids: SemanticCentroids | None) -> float:
    if vector is None or centroids is None:
        return 0.0
    complex_mat, simple_mat = centroids
    vec = _normalize_vec(vector, complex_mat.shape[-1])
    if vec is None:
        return 0.0
    margin = float(np.max(complex_mat @ vec) - np.max(simple_mat @ vec))
    if margin > SEMANTIC_MARGIN_FLOOR:
        return min(SEMANTIC_CAP, (margin - SEMANTIC_MARGIN_FLOOR) * SEMANTIC_SCALE)
    if margin < -SEMANTIC_MARGIN_FLOOR:
        return -min(SEMANTIC_CAP * 0.6, (-margin - SEMANTIC_MARGIN_FLOOR) * SEMANTIC_SCALE * 0.7)
    return 0.0


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(z, 30.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -30.0))
    return ez / (1.0 + ez)


class RouteTier(StrEnum):
    LOCAL_SMALL = "LOCAL_SMALL"
    CLOUD_FRONTIER = "CLOUD_FRONTIER"


class ComplexityBreakdown(BaseModel):
    reasoning: float
    code_syntax: float
    volume: float
    simple_discount: float
    semantic: float = 0.0


class ComplexityResult(BaseModel):
    score: float
    tier: RouteTier
    breakdown: ComplexityBreakdown


def score_prompt_complexity(
    prompt: str,
    threshold: float,
    vector: bytes | None = None,
    centroids: SemanticCentroids | None = None,
    *,
    probe: RouterProbe | None = None,
    system_prompt: str = "",
    turn_count: int = 1,
) -> ComplexityResult:
    """Score prompt difficulty P(cloud) in [0, 1]; `score >= threshold` routes to cloud tier."""
    f_fence, f_code, f_reasoning, f_simple, f_vol, f_ctx = extract_structural_features(
        prompt, system_prompt=system_prompt, turn_count=turn_count
    )

    # Mode 1: Calibrated pure-numpy logistic probe on unit embedding + structural features.
    # Breakdown fields report signed logit contributions (semantic includes bias so sum == raw logit).
    if vector is not None and probe is not None:
        vec = _normalize_vec(vector, probe.embedding_dim)
        if vec is not None:
            sem_logit = float(vec @ probe.w_emb) + probe.bias
            w_fence, w_code, w_reas, w_simp, w_vol, w_ctx = (float(x) for x in probe.w_struct)
            c_code = f_fence * w_fence + f_code * w_code
            c_reas = f_reasoning * w_reas + f_ctx * w_ctx
            c_vol = f_vol * w_vol
            c_simp = f_simple * w_simp
            logit = sem_logit + c_code + c_reas + c_vol + c_simp
            prob = round(_sigmoid(logit), 3)
            return ComplexityResult(
                score=prob,
                tier=RouteTier.CLOUD_FRONTIER if prob >= threshold else RouteTier.LOCAL_SMALL,
                breakdown=ComplexityBreakdown(
                    reasoning=round(c_reas, 2),
                    code_syntax=round(c_code, 2),
                    volume=round(c_vol, 2),
                    simple_discount=round(c_simp, 2),
                    semantic=round(sem_logit, 2),
                ),
            )

    # Mode 2/3: Structural + optional symmetric centroid fallback (custom embedder or ONNX offline)
    score_code = min(0.65, max(f_fence * _LEX_FENCE_WEIGHT, f_code * _LEX_CODE_WEIGHT) + (0.15 if f_fence and f_code > 0 else 0.0))
    score_reasoning = min(0.75, f_reasoning * _LEX_REASONING_WEIGHT + f_ctx * _LEX_CONTEXT_WEIGHT)
    score_volume = f_vol * _LEX_VOLUME_WEIGHT
    discount = SIMPLE_TASK_DISCOUNT if f_simple > 0 else 0.0
    score_semantic = _semantic_margin_score(vector, centroids)

    raw = score_reasoning + score_code + score_volume + score_semantic - discount
    final_score = round(max(0.0, min(1.0, raw)), 3)

    return ComplexityResult(
        score=final_score,
        tier=RouteTier.CLOUD_FRONTIER if final_score >= threshold else RouteTier.LOCAL_SMALL,
        breakdown=ComplexityBreakdown(
            reasoning=round(score_reasoning, 2),
            code_syntax=round(score_code, 2),
            volume=round(score_volume, 2),
            simple_discount=-round(discount, 2),
            semantic=round(score_semantic, 2),
        ),
    )
