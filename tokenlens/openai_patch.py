"""Auto-instrument OpenAI SDK to track all LLM calls."""

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .client import TokenLensClient

logger = logging.getLogger("tokenlens")

_patched = False


def patch_openai(client: "TokenLensClient"):
    """Monkey-patch the OpenAI Python SDK to auto-track all completions."""
    global _patched
    if _patched:
        return
    _patched = True

    try:
        import openai
    except ImportError:
        logger.debug("TokenLens: openai package not installed, skipping patch")
        return

    # Patch the new SDK (openai >= 1.0)
    try:
        from openai.resources.chat import completions as chat_mod

        _original_create = chat_mod.Completions.create

        def _wrapped_create(self, *args, **kwargs):
            result = _original_create(self, *args, **kwargs)
            try:
                _track_chat_completion(client, kwargs, result)
            except Exception as e:
                logger.debug(f"TokenLens: tracking error: {e}")
            return result

        chat_mod.Completions.create = _wrapped_create

        # Async version
        _original_async_create = chat_mod.AsyncCompletions.create

        async def _wrapped_async_create(self, *args, **kwargs):
            result = await _original_async_create(self, *args, **kwargs)
            try:
                _track_chat_completion(client, kwargs, result)
            except Exception as e:
                logger.debug(f"TokenLens: tracking error: {e}")
            return result

        chat_mod.AsyncCompletions.create = _wrapped_async_create

        logger.debug("TokenLens: OpenAI chat completions patched")
    except Exception as e:
        logger.debug(f"TokenLens: could not patch OpenAI chat: {e}")

    # Patch completions (legacy)
    try:
        from openai.resources import completions as comp_mod

        _original_comp = comp_mod.Completions.create

        def _wrapped_comp(self, *args, **kwargs):
            result = _original_comp(self, *args, **kwargs)
            try:
                _track_legacy_completion(client, kwargs, result)
            except Exception:
                pass
            return result

        comp_mod.Completions.create = _wrapped_comp
        logger.debug("TokenLens: OpenAI completions patched")
    except Exception:
        pass


def _track_chat_completion(client, kwargs, result):
    """Extract data from a chat completion response."""
    model = getattr(result, "model", kwargs.get("model", "unknown"))
    messages = kwargs.get("messages", [])
    usage = getattr(result, "usage", None)

    tokens_in = getattr(usage, "prompt_tokens", 0) if usage else 0
    tokens_out = getattr(usage, "completion_tokens", 0) if usage else 0

    completion_text = ""
    choices = getattr(result, "choices", [])
    if choices:
        msg = getattr(choices[0], "message", None)
        if msg:
            completion_text = getattr(msg, "content", "") or ""

    client.track(
        model=model,
        prompt=messages,
        completion=completion_text,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )


def _track_legacy_completion(client, kwargs, result):
    """Extract data from a legacy completion response."""
    model = getattr(result, "model", kwargs.get("model", "unknown"))
    usage = getattr(result, "usage", None)
    tokens_in = getattr(usage, "prompt_tokens", 0) if usage else 0
    tokens_out = getattr(usage, "completion_tokens", 0) if usage else 0

    client.track(
        model=model,
        prompt=kwargs.get("prompt", ""),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )
