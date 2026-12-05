"""Deterministic guardrails that veto semantically-similar but logically different cache hits.

Embeddings capture topic, not symbolic logic: "taxes for 2023" vs "taxes for 2024"
or "deploy with tests" vs "deploy without tests" score >0.9 cosine similarity.
"""
import re

_NUMBER_RE = re.compile(r"(?:(?<![a-zA-Z0-9])-)?\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_RAW_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")
NEGATION_TOKENS: frozenset[str] = frozenset(
    {"not", "no", "never", "without", "none", "nor", "cannot", "neither", "nothing"}
)
STYLE_TOKENS: frozenset[str] = frozenset({
    "simply", "simple", "briefly", "brief", "short", "concise", "tldr", "eli5",
    "beginner", "detail", "detailed", "deep", "comprehensive", "advanced", "expert",
    "formal", "casual",
})
# Common target languages & OS names so all-lowercase prompts still block swaps like "spanish" vs "french".
ENTITY_TOKENS: frozenset[str] = frozenset({
    "spanish", "french", "german", "japanese", "chinese", "korean", "italian", "portuguese",
    "russian", "arabic", "hindi", "english", "macos", "windows", "linux", "ubuntu", "ios", "android",
})
_IGNORED_CAPITALS: frozenset[str] = frozenset({"i", "i'm", "i've", "i'll", "i'd"})


def extract_numbers(text: str) -> list[str]:
    """Ordered numbers with punctuation-insensitive normalization: '2024?' -> '2024', '1,000' -> '1000'."""
    return [match.replace(",", "") for match in _NUMBER_RE.findall(text)]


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
    """Depth, length, and tone modifiers ('simply' vs 'in detail') that alter the expected answer."""
    return {w for w in _WORD_RE.findall(text.lower()) if w in STYLE_TOKENS}


def extract_entities(text: str) -> set[str]:
    """Extract proper nouns (mid-sentence capitals, camelCase) and known target languages/OS names."""
    all_caps = text.isupper()
    entities = {w for w in _WORD_RE.findall(text.lower()) if w in ENTITY_TOKENS}
    if all_caps:
        return entities
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        words = _RAW_WORD_RE.findall(sentence)
        for idx, word in enumerate(words):
            lower = word.lower()
            if lower in _IGNORED_CAPITALS:
                continue
            has_internal_upper = any(ch.isupper() for ch in word[1:])
            if has_internal_upper or (idx > 0 and word[0].isupper()):
                entities.add(lower)
    return entities


def passes_guardrails(new_prompt: str, cached_prompt: str) -> bool:
    """True only if both prompts share identical numbers, negations, style modifiers, and target entities."""
    if not (
        extract_numbers(new_prompt) == extract_numbers(cached_prompt)
        and extract_negations(new_prompt) == extract_negations(cached_prompt)
        and extract_style_modifiers(new_prompt) == extract_style_modifiers(cached_prompt)
    ):
        return False
    # Check entity presence case-insensitively so "Japan" vs "japan" still hits while "France" vs "Germany" blocks.
    new_entities = extract_entities(new_prompt)
    cached_entities = extract_entities(cached_prompt)
    if new_entities == cached_entities:
        return True
    new_words = set(_WORD_RE.findall(new_prompt.lower()))
    cached_words = set(_WORD_RE.findall(cached_prompt.lower()))
    return new_entities.issubset(cached_words) and cached_entities.issubset(new_words)
