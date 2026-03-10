"""
TokenLens — AI Spend Intelligence SDK

Track every LLM call automatically. Find duplicates, wasted spend, and optimization opportunities.

Quick start:
    import tokenlens
    tokenlens.init(api_key="tl_...")
    
    # That's it. All OpenAI and Anthropic calls are now tracked.

With LiteLLM:
    import litellm
    from tokenlens.litellm_callback import TokenLensCallback
    litellm.callbacks = [TokenLensCallback(api_key="tl_...")]
"""

__version__ = "0.1.0"

from .client import TokenLensClient
from .litellm_callback import TokenLensCallback

_client = None


def init(
    api_key: str = "",
    api_base: str = "https://tokenlens.co",
    auto_patch: bool = True,
    batch_size: int = 50,
    flush_interval: float = 30,
    debug: bool = False,
):
    """Initialize TokenLens SDK.
    
    This sets up background event batching and optionally patches the OpenAI
    and Anthropic SDKs to auto-track all LLM calls.
    
    Args:
        api_key: Your TokenLens API key (starts with tl_). 
                 Also reads from TOKENLENS_API_KEY env var.
        api_base: API endpoint (default: https://tokenlens.co)
        auto_patch: If True, monkey-patches OpenAI and Anthropic SDKs
        batch_size: Events per batch (default: 50)
        flush_interval: Seconds between background flushes (default: 30)
        debug: Enable debug logging
    """
    import os
    
    global _client
    
    key = api_key or os.environ.get("TOKENLENS_API_KEY", "")
    base = api_base or os.environ.get("TOKENLENS_API_BASE", "https://tokenlens.co")
    
    if not key:
        import logging
        logging.getLogger("tokenlens").warning(
            "TokenLens: No API key provided. Set TOKENLENS_API_KEY env var "
            "or pass api_key to tokenlens.init()."
        )
        return

    _client = TokenLensClient(
        api_key=key,
        api_base=base,
        batch_size=batch_size,
        flush_interval=flush_interval,
        debug=debug,
    )

    if auto_patch:
        from .openai_patch import patch_openai
        from .anthropic_patch import patch_anthropic
        patch_openai(_client)
        patch_anthropic(_client)


def track(
    model: str = "unknown",
    prompt="",
    completion: str = "",
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost: float = 0.0,
    caller_tag: str = "",
    metadata: dict = None,
):
    """Manually track an LLM call.
    
    Use this if auto-patching doesn't cover your use case (e.g., custom
    LLM clients, non-standard APIs, or pre-computed token counts).
    """
    if _client:
        _client.track(
            model=model,
            prompt=prompt,
            completion=completion,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            caller_tag=caller_tag,
            metadata=metadata,
        )


def flush():
    """Force-send all pending events."""
    if _client:
        _client.flush()


def shutdown():
    """Flush and stop the background thread."""
    if _client:
        _client.shutdown()


def stats() -> dict:
    """Get SDK stats (queued, sent, errors)."""
    if _client:
        return _client.stats
    return {"queued": 0, "total_sent": 0, "total_errors": 0}
