"""Auto-instrument Anthropic SDK to track all LLM calls."""

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .client import TokenLensClient

logger = logging.getLogger("tokenlens")

_patched = False


def patch_anthropic(client: "TokenLensClient"):
    """Monkey-patch the Anthropic Python SDK to auto-track all messages."""
    global _patched
    if _patched:
        return
    _patched = True

    try:
        import anthropic
    except ImportError:
        logger.debug("TokenLens: anthropic package not installed, skipping patch")
        return

    try:
        from anthropic.resources import messages as msg_mod

        _original_create = msg_mod.Messages.create

        def _wrapped_create(self, *args, **kwargs):
            result = _original_create(self, *args, **kwargs)
            try:
                _track_message(client, kwargs, result)
            except Exception as e:
                logger.debug(f"TokenLens: tracking error: {e}")
            return result

        msg_mod.Messages.create = _wrapped_create

        # Async version
        try:
            _original_async = msg_mod.AsyncMessages.create

            async def _wrapped_async(self, *args, **kwargs):
                result = await _original_async(self, *args, **kwargs)
                try:
                    _track_message(client, kwargs, result)
                except Exception as e:
                    logger.debug(f"TokenLens: tracking error: {e}")
                return result

            msg_mod.AsyncMessages.create = _wrapped_async
        except AttributeError:
            pass

        logger.debug("TokenLens: Anthropic messages patched")
    except Exception as e:
        logger.debug(f"TokenLens: could not patch Anthropic: {e}")


def _track_message(client, kwargs, result):
    """Extract data from an Anthropic message response."""
    model = getattr(result, "model", kwargs.get("model", "unknown"))
    messages = kwargs.get("messages", [])
    system = kwargs.get("system", "")

    # Build prompt from system + messages
    prompt_parts = []
    if system:
        if isinstance(system, str):
            prompt_parts.append(system)
        elif isinstance(system, list):
            prompt_parts.extend(
                b.get("text", "") for b in system if isinstance(b, dict)
            )
    for m in messages:
        if isinstance(m, dict):
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("type") == "text"
                )
            prompt_parts.append(str(content))

    usage = getattr(result, "usage", None)
    tokens_in = getattr(usage, "input_tokens", 0) if usage else 0
    tokens_out = getattr(usage, "output_tokens", 0) if usage else 0

    # Extract completion text
    completion_text = ""
    content_blocks = getattr(result, "content", [])
    for block in content_blocks:
        if getattr(block, "type", "") == "text":
            completion_text += getattr(block, "text", "")

    client.track(
        model=model,
        prompt="\n".join(prompt_parts),
        completion=completion_text,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )
