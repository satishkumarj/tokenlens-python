"""LiteLLM callback integration for TokenLens.

Usage with LiteLLM:
    import litellm
    from tokenlens.litellm_callback import TokenLensCallback
    
    litellm.callbacks = [TokenLensCallback(api_key="tl_...")]
    
    # All litellm.completion() calls are now tracked automatically
    response = litellm.completion(model="gpt-4o", messages=[...])

Usage with LiteLLM Proxy (config.yaml):
    litellm_settings:
      callbacks:
        - tokenlens
    environment_variables:
      TOKENLENS_API_KEY: "tl_..."
"""

import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger("tokenlens")


class TokenLensCallback:
    """LiteLLM custom callback that streams usage data to TokenLens.
    
    Implements the litellm.integrations.custom_logger.CustomLogger interface.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        debug: bool = False,
    ):
        self.api_key = api_key or os.environ.get("TOKENLENS_API_KEY", "")
        self.api_base = api_base or os.environ.get(
            "TOKENLENS_API_BASE", "https://tokenlens.co"
        )
        self.debug = debug

        if not self.api_key:
            logger.warning(
                "TokenLens: No API key set. Set TOKENLENS_API_KEY env var "
                "or pass api_key to TokenLensCallback()."
            )
            return

        from .client import TokenLensClient

        self._client = TokenLensClient(
            api_key=self.api_key,
            api_base=self.api_base,
            debug=debug,
        )

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        """Called by LiteLLM after a successful completion."""
        if not hasattr(self, "_client"):
            return

        try:
            model = kwargs.get("model", "unknown")
            messages = kwargs.get("messages", [])
            
            # Extract usage
            usage = {}
            if hasattr(response_obj, "usage"):
                u = response_obj.usage
                usage = {
                    "prompt_tokens": getattr(u, "prompt_tokens", 0),
                    "completion_tokens": getattr(u, "completion_tokens", 0),
                }
            elif isinstance(response_obj, dict):
                usage = response_obj.get("usage", {})

            # Extract completion text
            completion = ""
            choices = getattr(response_obj, "choices", [])
            if not choices and isinstance(response_obj, dict):
                choices = response_obj.get("choices", [])
            if choices:
                choice = choices[0]
                msg = getattr(choice, "message", None)
                if msg:
                    completion = getattr(msg, "content", "") or ""
                elif isinstance(choice, dict):
                    completion = choice.get("message", {}).get("content", "")

            # Caller tag from metadata
            metadata = kwargs.get("metadata", {}) or {}
            caller_tag = metadata.get("caller", metadata.get("user", ""))

            self._client.track(
                model=model,
                prompt=messages,
                completion=completion,
                tokens_in=usage.get("prompt_tokens", 0),
                tokens_out=usage.get("completion_tokens", 0),
                caller_tag=str(caller_tag),
                metadata={"source": "litellm", "latency_ms": int((end_time - start_time).total_seconds() * 1000)},
            )
        except Exception as e:
            if self.debug:
                logger.warning(f"TokenLens callback error: {e}")

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        """Called by LiteLLM after a failed completion. We skip failures."""
        pass

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        """Async version — delegates to sync."""
        self.log_success_event(kwargs, response_obj, start_time, end_time)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        """Async version — delegates to sync."""
        pass
