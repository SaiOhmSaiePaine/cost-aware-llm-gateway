"""Guardrails must veto numerically, directionally, or logically divergent cache hits without blocking synonyms."""
import pytest

from src.cache.guardrails import extract_negations, extract_numbers, passes_guardrails


@pytest.mark.parametrize(
    ("new", "cached"),
    [
        ("Calculate taxes for 2024", "Calculate taxes for 2025"),
        ("Give me 5 ideas", "Give me 10 ideas"),
        ("Summarize the report", "Summarize the 2024 report"),
        ("What is 10 divided by 2?", "What is 2 divided by 10?"),
        ("Deploy with tests", "Deploy without tests"),
        ("Is this safe to run", "Is this not safe to run"),
        ("I do want logs", "I don't want logs"),
        ("I do want logs", "I don’t want logs"),
        ("Explain recursion simply", "Explain recursion in detail"),
        ("Explain recursion", "Explain recursion briefly"),
        ("Convert -40C to Fahrenheit", "Convert 40C to Fahrenheit"),
        ("Balance is -500 dollars", "Balance is 500 dollars"),
        ("Explain ipv4", "Explain ipv6"),
        ("Compare sha256 and md5", "Compare sha512 and md5"),
        ("Translate 'good morning' into Spanish.", "Translate 'good morning' into French."),
        ("translate good morning into spanish", "translate good morning into french"),
        ("How do I install Python on macOS?", "How do I install Python on Windows?"),
        ("What is the capital of France?", "What is the capital of Germany?"),
        # Lowercase entities, directional swaps, polar opposites, HTTP methods
        ("what is the capital of france?", "what is the capital of germany?"),
        ("write binary search in python", "write binary search in rust"),
        ("explain tcp", "explain udp"),
        ("Convert Celsius to Fahrenheit", "Convert Fahrenheit to Celsius"),
        ("Convert USD to EUR", "Convert EUR to USD"),
        ("Translate English to Japanese", "Translate Japanese to English"),
        ("Advantages of microservices", "Disadvantages of microservices"),
        ("How to install Python on Mac?", "How to uninstall Python on Mac?"),
        ("Sort an array in ascending order", "Sort an array in descending order"),
        ("How to encrypt a file in Linux?", "How to decrypt a file in Linux?"),
        ("How to read a JSON file in Python?", "How to write a JSON file in Python?"),
        ("what is a get request in http?", "what is a post request in http?"),
        # C / C++ / C#, non-adjacent directional pairs, titles/acronyms/tech domains, inflected opposites, arithmetic
        ("Write binary search in C++", "Write binary search in C"),
        ("Write binary search in C++", "Write binary search in C#"),
        ("Convert 100 degrees Celsius to degrees Fahrenheit", "Convert 100 degrees Fahrenheit to degrees Celsius"),
        ("Convert Python code to Rust", "Convert Rust code to Python"),
        ("Translate English text to Spanish", "Translate Spanish text to English"),
        ("Convert C++ to Rust", "Convert Rust to C++"),
        ("Who is Dr. Smith?", "Who is Dr. Jones?"),
        ("U.S. history overview", "U.K. history overview"),
        ("Node.js tutorial", "Svelte.js tutorial"),
        ("Installing Python on Linux", "Uninstalling Python on Linux"),
        ("Enabled dark mode in Chrome", "Disabled dark mode in Chrome"),
        ("Encrypting files in Linux", "Decrypting files in Linux"),
        ("Calculate 10-5", "Calculate 10+5"),
        ("List 1,2,3", "List 123"),
        ("Explain left join in SQL", "Explain right join in SQL"),
    ],
)
def test_blocks_divergent_prompts(new: str, cached: str) -> None:
    assert passes_guardrails(new, cached) is False


@pytest.mark.parametrize(
    ("new", "cached"),
    [
        ("Translate 'hello friend' into Spanish.", "Can you translate hello friend to Spanish?"),
        ("What is the capital of Japan?", "what is the capital of japan?"),
        ("What is the capital of Japan?", "Tell me Japan's capital city"),  # possessive 's normalized
        ("What happened in 2024?", "what happened in 2024"),  # trailing punctuation ignored
        ("Price is $1,000", "price is 1000"),  # thousands separator ignored
        ("Calculate 10-5", "Calculate 10 - 5"),  # binary minus spacing normalized
        ("Don't use recursion", "Do not use recursion"),  # contraction == 'not'
        ("Don’t use recursion", "Do not use recursion"),  # curly apostrophe == 'not'
        ("Why can't I connect?", "Why cannot I connect?"),  # can't == cannot == 'not'
        # Canonical style buckets allow synonyms without false blocking
        ("Explain recursion simply", "Explain recursion in simple terms"),
        ("Summarize this briefly", "Give a short summary of this"),
        ("Explain recursion in detail", "Give a detailed explanation of recursion"),
        # Casual words must NOT false-veto benign paraphrases
        ("How do I center a div in CSS?", "What's the best way to center a div using CSS?"),
        ("Why do I get an HTTP 404?", "Why do I get an HTTP 404 on my blog post?"),
        ("Remove a stain left on my shirt", "The right way to remove a stain on my shirt"),
    ],
)
def test_allows_equivalent_prompts(new: str, cached: str) -> None:
    assert passes_guardrails(new, cached) is True


def test_extract_numbers_normalizes_punctuation_and_preserves_order() -> None:
    assert extract_numbers("Is it 2024? Costs $1,250.50 total.") == ["2024", "1250.50"]


def test_extract_negations_handles_contractions() -> None:
    assert extract_negations("It isn't done and never will be") == {"not", "never"}
    assert extract_negations("Nothing here") == {"nothing"}
    assert extract_negations("Notice the note") == set()  # substrings must not match
