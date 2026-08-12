"""
Provider helpers for the LangChain chat models used across the team.

The agents accept any LangChain chat model, so provider-specific quirks live
here instead of being repeated in each agent or app.
"""

from __future__ import annotations

from typing import Any, Optional

# Anthropic model ids are stable strings without date suffixes.
ANTHROPIC_DEFAULT_MODEL = "claude-opus-5"

ANTHROPIC_MODEL_CHOICES = [
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-opus-4-8",
    "claude-haiku-4-5",
]

# langchain-anthropic defaults to 1024 output tokens, which truncates the code
# and JSON the agents generate. Give Claude enough room (thinking is on by
# default on Claude Opus 5 and shares this budget with the response).
ANTHROPIC_DEFAULT_MAX_TOKENS = 16000


def is_anthropic_chat_model(llm: Any) -> bool:
    """
    Return True when `llm` is an Anthropic (Claude) chat model, or a model name
    that refers to one.
    """
    if isinstance(llm, str):
        return llm.strip().lower().startswith("claude")

    if llm is None:
        return False

    cls = type(llm)
    if "anthropic" in cls.__name__.lower():
        return True
    if "anthropic" in (getattr(cls, "__module__", "") or "").lower():
        return True

    model_name = getattr(llm, "model", None) or getattr(llm, "model_name", None)
    return isinstance(model_name, str) and model_name.strip().lower().startswith(
        "claude"
    )


def supports_temperature(llm: Any) -> bool:
    """
    Return True when the model accepts a `temperature` sampling parameter.

    Current Claude models (Claude Opus 5, Opus 4.7+, Sonnet 5, Fable 5) removed
    `temperature`/`top_p`/`top_k` and reject requests that set them, so callers
    must steer behavior through prompting instead.
    """
    return not is_anthropic_chat_model(llm)


def set_temperature(llm: Any, temperature: float) -> Any:
    """
    Best-effort `temperature` assignment on an already-built chat model.

    No-op for providers that do not accept the parameter. Returns `llm`.
    """
    if not supports_temperature(llm):
        return llm
    try:
        llm.temperature = temperature
    except Exception:
        pass
    return llm


def bind_temperature(llm: Any, temperature: float) -> Any:
    """
    Return `llm` bound to `temperature`, or unchanged when the provider does not
    accept the parameter.
    """
    if not supports_temperature(llm) or not hasattr(llm, "bind"):
        return llm
    try:
        return llm.bind(temperature=temperature)
    except Exception:
        return llm


def anthropic_is_available() -> bool:
    """Return True when `langchain-anthropic` can be imported."""
    try:
        import langchain_anthropic  # noqa: F401
    except Exception:
        return False
    return True


def make_anthropic_chat_model(
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    max_tokens: Optional[int] = None,
    **kwargs: Any,
):
    """
    Build a `ChatAnthropic` model configured for the agents in this package.

    Args:
        model: Claude model id (default: `claude-opus-5`).
        api_key: Anthropic API key. When omitted, the SDK reads
            `ANTHROPIC_API_KEY` from the environment.
        max_tokens: Output token budget (default: 16000).
        **kwargs: Passed through to `ChatAnthropic`.

    Note:
        `temperature` is intentionally not set — current Claude models reject it.
    """
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "Claude support requires `langchain-anthropic`. "
            "Install it with `pip install langchain-anthropic`."
        ) from e

    llm_kwargs: dict[str, Any] = {
        "model": (model or ANTHROPIC_DEFAULT_MODEL).strip(),
        "max_tokens": max_tokens or ANTHROPIC_DEFAULT_MAX_TOKENS,
    }
    if api_key:
        llm_kwargs["api_key"] = api_key
    llm_kwargs.update(kwargs)

    return ChatAnthropic(**llm_kwargs)
