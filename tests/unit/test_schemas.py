"""Unit tests for ChatCompletionRequest input normalization & Swagger UI edge cases."""
import pytest
from pydantic import ValidationError

from src.api.schemas import ChatCompletionRequest


def test_prompt_wins_when_messages_has_swagger_string_placeholder() -> None:
    """In /docs, Swagger pre-fills messages=[{role: user, content: 'string'}]. Editing `prompt` must work."""
    req = ChatCompletionRequest.model_validate(
        {
            "model": "auto-router",
            "messages": [{"role": "user", "content": "string"}],
            "prompt": "What is the capital of Japan?",
            "stream": False,
            "simulate_cloud_outage": False,
        }
    )
    assert req.to_turns()[-1].content == "What is the capital of Japan?"


def test_prompt_works_even_when_swagger_messages_has_system_role_placeholder() -> None:
    """If Swagger pre-fills role='system' with content='string', `prompt` must still succeed without 422."""
    req = ChatCompletionRequest.model_validate(
        {
            "model": "auto-router",
            "messages": [{"role": "system", "content": "string"}],
            "prompt": "Explain B-tree indexes",
        }
    )
    turns = req.to_turns()
    assert len(turns) == 1
    assert turns[0].content == "Explain B-tree indexes"


def test_messages_works_when_prompt_has_swagger_string_placeholder() -> None:
    """If the user edits `messages[0].content` and leaves `prompt: 'string'`, `messages` must be used."""
    req = ChatCompletionRequest.model_validate(
        {
            "model": "auto-router",
            "messages": [{"role": "user", "content": "Hello from messages"}],
            "prompt": "string",
        }
    )
    assert req.to_turns()[-1].content == "Hello from messages"


def test_both_swagger_placeholders_rejected_with_422() -> None:
    """Clicking Execute without changing either 'string' placeholder should raise a clear 422 error."""
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate(
            {
                "model": "auto-router",
                "messages": [{"role": "user", "content": "string"}],
                "prompt": "string",
            }
        )


def test_single_field_literal_string_is_allowed_and_oversized_prompt_rejected() -> None:
    """An SDK caller sending only `messages` with content='string' succeeds, while >100k chars fails."""
    req = ChatCompletionRequest.model_validate({"messages": [{"role": "user", "content": "string"}]})
    assert req.to_turns()[0].content == "string"

    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"prompt": "a" * 100_001})


def test_multi_turn_history_preserved_when_prompt_also_provided() -> None:
    """Sending multi-turn `messages` alongside `prompt` must not strip earlier user turns."""
    req = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "content": "Turn 2"},
                {"role": "user", "content": "Turn 3"},
            ],
            "prompt": "Turn 3",
        }
    )
    assert [(t.role, t.content) for t in req.to_turns()] == [
        ("user", "Turn 1"),
        ("assistant", "Turn 2"),
        ("user", "Turn 3"),
    ]

    # When `prompt` matches a trailing system or assistant message, it must still append as a user turn
    req_sys = ChatCompletionRequest.model_validate(
        {"messages": [{"role": "system", "content": "Hello"}], "prompt": "Hello"}
    )
    assert [(t.role, t.content) for t in req_sys.to_turns()] == [("system", "Hello"), ("user", "Hello")]


def test_messages_list_exceeding_max_turns_rejected() -> None:
    """Requests with >256 messages or >4096 max_tokens must fail validation."""
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"messages": [{"role": "user", "content": "hi"}] * 257})
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"prompt": "hi", "max_tokens": 4097})
