"""Deterministic guardrails that veto semantically-similar but logically different cache hits.

Embeddings capture topic, not symbolic logic: "taxes for 2023" vs "taxes for 2024",
"Convert Celsius to Fahrenheit" vs "Convert Fahrenheit to Celsius", or
"Advantages of X" vs "Disadvantages of X" score >0.90 cosine similarity.
"""
import re

_ARITH_OP_RE = re.compile(r"(?<=\d)\s*([+\-*/])\s*(?=\d)")
_NUMBER_RE = re.compile(r"(?:(?<![a-zA-Z0-9])-)?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?")
_WORD_RE = re.compile(r"c\+\+|c#|[a-z]+(?:'[a-z]+)?")
_RAW_WORD_RE = re.compile(r"[Cc]\+\+|[Cc]#|[A-Za-z]+(?:'[A-Za-z]+)?")
# Avoid splitting sentences after titles (Dr., Mr., Ms., Prof., St.) or uppercase acronyms (U.S., U.K.).
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bProf)(?<!\bSt)(?<![A-Z])[.!?](?:\s+|$)|\n+"
)
_DOTTED_ACRONYM_RE = re.compile(r"\b(?:[A-Z]\.){2,}")
_DOTTED_TECH_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*\.(?:js|ts|py|go|rs|io|net|ai)\b", re.IGNORECASE)
_DIRECTION_PREP_RE = re.compile(r"\b(?:to|into|from)\b")
_HTTP_VERB_PHRASE_RE = re.compile(
    r"\b(?:(get|post|put|patch|delete)\s+(?:request|method|endpoint|route|call|api)s?"
    r"|http\s+(get|post|put|patch|delete))\b",
    re.IGNORECASE,
)
_HTTP_CTX_RE = re.compile(r"\b(?:http|https|request|endpoint|api|rest|method|route|webhook)\b", re.IGNORECASE)
_UPPER_HTTP_METHOD_RE = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE)\b")
_SQL_JOIN_RE = re.compile(r"\b(left|right|inner|outer|cross|full)\s+join\b", re.IGNORECASE)

NEGATION_TOKENS: frozenset[str] = frozenset(
    {"not", "no", "never", "without", "none", "nor", "cannot", "neither", "nothing"}
)

# Canonicalize equivalent style modifiers so "simply" == "simple" and "briefly" == "short",
# while still blocking genuine depth/tone conflicts ("simple" vs "detailed", "formal" vs "casual").
STYLE_BUCKETS: dict[str, str] = {
    "simply": "simple", "simple": "simple", "eli5": "simple", "beginner": "simple",
    "briefly": "short", "brief": "short", "short": "short", "concise": "short",
    "tldr": "short", "succinct": "short", "succinctly": "short",
    "detail": "detailed", "detailed": "detailed", "deep": "detailed",
    "comprehensive": "detailed", "thorough": "detailed", "advanced": "detailed", "expert": "detailed",
    "formal": "formal", "professional": "formal",
    "casual": "casual", "informal": "casual",
}

# Lowercase-safe entity vocabulary: languages, OS/clouds, programming tech, protocols, units, currencies, countries.
ENTITY_TOKENS: frozenset[str] = frozenset({
    # Human languages
    "spanish", "french", "german", "japanese", "chinese", "korean", "italian", "portuguese",
    "russian", "arabic", "hindi", "english", "dutch", "polish", "turkish", "thai", "vietnamese", "swedish",
    # OS & cloud platforms
    "macos", "mac", "windows", "linux", "ubuntu", "debian", "ios", "android", "aws", "gcp", "azure",
    # Programming languages, databases, frameworks & protocols
    "python", "javascript", "typescript", "rust", "golang", "java", "kotlin", "swift", "ruby",
    "php", "perl", "scala", "elixir", "c++", "c#", "sql", "postgres", "postgresql", "mysql",
    "sqlite", "mongodb", "redis", "kafka", "docker", "kubernetes", "react", "vue", "angular",
    "nextjs", "fastapi", "django", "flask", "express", "tcp", "udp", "http", "https", "dns",
    "ssh", "grpc", "graphql", "rest", "oauth", "jwt",
    # Units & currencies (critical for directional conversions)
    "celsius", "fahrenheit", "kelvin", "usd", "eur", "gbp", "jpy", "cad", "aud", "cny", "inr",
    "btc", "eth", "miles", "kilometers", "km", "pounds", "kilograms", "kg", "ounces", "grams",
    "liters", "gallons",
    # Major countries (protects all-lowercase geography prompts)
    "france", "germany", "japan", "china", "india", "brazil", "canada", "australia", "italy",
    "spain", "mexico", "korea", "russia", "uk", "usa", "thailand", "vietnam", "singapore",
})

# Exact polar-opposite groups: block when BOTH prompts contain members of a group and they differ.
_OPPOSITE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"start", "stop", "starting", "stopping", "started", "stopped"}),
    frozenset({"add", "remove", "adding", "removing", "added", "removed"}),
    frozenset({"push", "pull", "pushing", "pulling"}),
    frozenset({"read", "write", "reading", "writing"}),
    frozenset({"ascending", "descending"}),
    frozenset({"asc", "desc"}),
    frozenset({"min", "max"}),
    frozenset({"minimum", "maximum"}),
    frozenset({"pros", "cons"}),
    frozenset({"boiling", "freezing"}),
    frozenset({"melting", "freezing"}),
    frozenset({"best", "worst"}),
    frozenset({"oldest", "newest"}),
    frozenset({"largest", "smallest"}),
    frozenset({"fastest", "slowest"}),
    frozenset({"highest", "lowest"}),
    frozenset({"buy", "sell", "buying", "selling"}),
    frozenset({"before", "after"}),
    frozenset({"sync", "async"}),
    frozenset({"synchronous", "asynchronous"}),
    frozenset({"public", "private"}),
    frozenset({"sort", "reverse", "sorting", "reversing"}),
    frozenset({"inner", "outer"}),
    frozenset({"client", "server"}),
    frozenset({"frontend", "backend"}),
)

# Stemmed opposite pairs so inflections ("installing"/"uninstalling", "encrypted"/"decrypted") also block.
_OPPOSITE_STEM_PAIRS: tuple[tuple[str, str], ...] = (
    ("install", "uninstall"),
    ("enabl", "disabl"),
    ("encod", "decod"),
    ("encrypt", "decrypt"),
    ("compress", "decompress"),
    ("serializ", "deserializ"),
    ("increas", "decreas"),
    ("creat", "delet"),
    ("upload", "download"),
    ("import", "export"),
    ("advantag", "disadvantag"),
    ("benefit", "drawback"),
    ("symptom", "treatment"),
)
_IGNORED_CAPITALS: frozenset[str] = frozenset({"i", "i'm", "i've", "i'll", "i'd"})


def _strip_possessive(word: str) -> str:
    return word[:-2] if word.endswith("'s") and len(word) > 2 else word


def _ordered_tokens(text: str) -> list[str]:
    clean = text.lower().replace("’", "'")
    return [_strip_possessive(w) for w in _WORD_RE.findall(clean)]


def _normalized_words(text: str) -> set[str]:
    return set(_ordered_tokens(text))


def extract_numbers(text: str) -> list[str]:
    """Ordered numbers with punctuation-insensitive normalization: '2024?' -> '2024', '1,000' -> '1000'."""
    # Replace binary arithmetic operators with spaces so '10 - 5' and '10-5' both yield ['10', '5'].
    norm = _ARITH_OP_RE.sub(" ", text)
    return [match.replace(",", "") for match in _NUMBER_RE.findall(norm)]


def extract_negations(text: str) -> set[str]:
    """Negation markers, treating contractions like "don't" / "isn't" (including curly '’') and 'cannot' as 'not'."""
    negations: set[str] = set()
    for word in _WORD_RE.findall(text.lower().replace("’", "'")):
        if word in NEGATION_TOKENS:
            negations.add("not" if word == "cannot" else word)
        elif word.endswith("n't"):
            negations.add("not")
    return negations


def extract_style_modifiers(text: str) -> set[str]:
    """Canonicalized depth, length, and tone buckets ('simply' == 'simple', 'briefly' == 'short')."""
    return {STYLE_BUCKETS[w] for w in _normalized_words(text) if w in STYLE_BUCKETS}


def extract_entities(text: str) -> set[str]:
    """Extract proper nouns (mid-sentence capitals, camelCase, dotted acronyms/tech) and lowercase domain entities."""
    clean = text.replace("’", "'")
    all_caps = clean.isupper()
    entities = {w for w in _normalized_words(clean) if w in ENTITY_TOKENS}
    for m in _DOTTED_ACRONYM_RE.findall(clean):
        entities.add(m.lower())
    for m in _DOTTED_TECH_RE.findall(clean):
        entities.add(m.lower())
    if all_caps:
        return entities
    for sentence in _SENTENCE_SPLIT_RE.split(clean):
        words = _RAW_WORD_RE.findall(sentence)
        for idx, word in enumerate(words):
            lower = word.lower()
            if lower in _IGNORED_CAPITALS:
                continue
            has_internal_upper = any(ch.isupper() for ch in word[1:])
            if has_internal_upper or (idx > 0 and word[0].isupper()):
                entities.add(_strip_possessive(lower))
    return entities


def _ordered_entity_sequence(text: str, entities: set[str]) -> list[str]:
    """First-appearance order of known entities in `text` (handles non-adjacent '100 degrees Celsius to Fahrenheit')."""
    seen: set[str] = set()
    order: list[str] = []
    for tok in _ordered_tokens(text):
        if tok in entities and tok not in seen:
            seen.add(tok)
            order.append(tok)
    return order


def _extract_http_methods(text: str) -> set[str]:
    methods = {(g1 or g2).lower() for g1, g2 in _HTTP_VERB_PHRASE_RE.findall(text)}
    if _HTTP_CTX_RE.search(text):
        methods.update(m.lower() for m in _UPPER_HTTP_METHOD_RE.findall(text))
    return methods


def _has_opposite_conflict(new_text: str, cached_text: str, new_words: set[str], cached_words: set[str]) -> bool:
    for group in _OPPOSITE_GROUPS:
        a_hits = new_words & group
        b_hits = cached_words & group
        if a_hits and b_hits and a_hits != b_hits:
            return True

    for stem_a, stem_b in _OPPOSITE_STEM_PAIRS:
        a_side = ({0} if any(w.startswith(stem_a) for w in new_words) else set()) | (
            {1} if any(w.startswith(stem_b) for w in new_words) else set()
        )
        b_side = ({0} if any(w.startswith(stem_a) for w in cached_words) else set()) | (
            {1} if any(w.startswith(stem_b) for w in cached_words) else set()
        )
        if a_side and b_side and a_side != b_side:
            return True

    a_http, b_http = _extract_http_methods(new_text), _extract_http_methods(cached_text)
    if a_http and b_http and a_http != b_http:
        return True

    a_join = {m.lower() for m in _SQL_JOIN_RE.findall(new_text)}
    b_join = {m.lower() for m in _SQL_JOIN_RE.findall(cached_text)}
    if a_join and b_join and a_join != b_join:
        return True

    return False


def passes_guardrails(new_prompt: str, cached_prompt: str) -> bool:
    """True only if prompts match on numbers, arithmetic ops, negations, style buckets, entities, order, and polarity."""
    if not (
        extract_numbers(new_prompt) == extract_numbers(cached_prompt)
        and _ARITH_OP_RE.findall(new_prompt) == _ARITH_OP_RE.findall(cached_prompt)
        and extract_negations(new_prompt) == extract_negations(cached_prompt)
        and extract_style_modifiers(new_prompt) == extract_style_modifiers(cached_prompt)
    ):
        return False

    new_words = _normalized_words(new_prompt)
    cached_words = _normalized_words(cached_prompt)
    if _has_opposite_conflict(new_prompt, cached_prompt, new_words, cached_words):
        return False

    new_entities = extract_entities(new_prompt)
    cached_entities = extract_entities(cached_prompt)
    if new_entities != cached_entities:
        # Include dotted tokens in word checks so case-insensitive dotted matches still pass.
        new_lookup = new_words | {m.lower() for m in _DOTTED_ACRONYM_RE.findall(new_prompt)} | {m.lower() for m in _DOTTED_TECH_RE.findall(new_prompt)}
        cached_lookup = cached_words | {m.lower() for m in _DOTTED_ACRONYM_RE.findall(cached_prompt)} | {m.lower() for m in _DOTTED_TECH_RE.findall(cached_prompt)}
        if not (new_entities.issubset(cached_lookup) and cached_entities.issubset(new_lookup)):
            return False

    # Preserve entity order on directional prompts ("100 degrees Celsius to Fahrenheit" vs reversed).
    shared_entities = new_entities | cached_entities
    if len(shared_entities) >= 2 and (
        _DIRECTION_PREP_RE.search(new_prompt.lower()) or _DIRECTION_PREP_RE.search(cached_prompt.lower())
    ):
        if _ordered_entity_sequence(new_prompt, shared_entities) != _ordered_entity_sequence(
            cached_prompt, shared_entities
        ):
            return False

    return True
