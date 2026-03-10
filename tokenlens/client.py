"""TokenLens SDK — Background client for batching and sending LLM usage events."""

import atexit
import json
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.request import Request, urlopen
from urllib.error import URLError

logger = logging.getLogger("tokenlens")

DEFAULT_API_BASE = "https://tokenlens.co"
BATCH_SIZE = 50
FLUSH_INTERVAL = 30  # seconds


class TokenLensClient:
    """Lightweight HTTP client that batches events and sends them in the background."""

    def __init__(
        self,
        api_key: str,
        api_base: str = DEFAULT_API_BASE,
        batch_size: int = BATCH_SIZE,
        flush_interval: float = FLUSH_INTERVAL,
        debug: bool = False,
    ):
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.debug = debug
        self._queue: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        self._running = True
        self._total_sent = 0
        self._total_errors = 0

        # Background flush thread
        self._thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._thread.start()

        # Flush on exit
        atexit.register(self.shutdown)

        if debug:
            logger.setLevel(logging.DEBUG)
            if not logger.handlers:
                logger.addHandler(logging.StreamHandler())

    def track(
        self,
        model: str = "unknown",
        prompt: Any = "",
        completion: str = "",
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost: float = 0.0,
        caller_tag: str = "",
        metadata: Optional[Dict] = None,
        timestamp: Optional[str] = None,
    ):
        """Track a single LLM call. Thread-safe, non-blocking."""
        # Normalize prompt
        prompt_str = ""
        if isinstance(prompt, str):
            prompt_str = prompt
        elif isinstance(prompt, list):
            # messages array
            parts = []
            for m in prompt:
                if isinstance(m, dict):
                    content = m.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(
                            p.get("text", "") for p in content
                            if isinstance(p, dict)
                        )
                    parts.append(str(content))
            prompt_str = "\n".join(parts)
        else:
            prompt_str = str(prompt)

        event = {
            "model": model,
            "prompt": prompt_str[:8000],  # Cap to avoid huge payloads
            "completion": completion[:2000] if completion else "",
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost": cost,
            "caller_tag": caller_tag,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            event["metadata"] = metadata

        with self._lock:
            self._queue.append(event)
            if len(self._queue) >= self.batch_size:
                self._do_flush()

    def flush(self):
        """Force flush all pending events."""
        with self._lock:
            self._do_flush()

    def shutdown(self):
        """Flush remaining events and stop background thread."""
        self._running = False
        self.flush()

    def _flush_loop(self):
        while self._running:
            time.sleep(self.flush_interval)
            with self._lock:
                if self._queue:
                    self._do_flush()

    def _do_flush(self):
        """Send all queued events. Must be called with self._lock held."""
        if not self._queue:
            return
        batch = self._queue[:]
        self._queue.clear()

        # Send in a separate thread to avoid blocking
        threading.Thread(
            target=self._send_batch, args=(batch,), daemon=True
        ).start()

    def _send_batch(self, events: List[Dict]):
        """HTTP POST batch to TokenLens API."""
        url = f"{self.api_base}/api/ingest"
        payload = json.dumps({"events": events}).encode("utf-8")

        req = Request(url, data=payload, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Authorization", f"ApiKey {self.api_key}")
        req.add_header("User-Agent", "tokenlens-python-sdk/0.1.0")

        try:
            resp = urlopen(req, timeout=10)
            body = json.loads(resp.read().decode())
            self._total_sent += len(events)
            if self.debug:
                logger.debug(
                    f"TokenLens: sent {len(events)} events → "
                    f"{body.get('ingested', 0)} ingested, "
                    f"{body.get('clusters_found', 0)} clusters"
                )
        except URLError as e:
            self._total_errors += len(events)
            if self.debug:
                logger.warning(f"TokenLens: failed to send {len(events)} events: {e}")
        except Exception as e:
            self._total_errors += len(events)
            if self.debug:
                logger.warning(f"TokenLens: unexpected error: {e}")

    @property
    def stats(self) -> Dict[str, int]:
        return {
            "queued": len(self._queue),
            "total_sent": self._total_sent,
            "total_errors": self._total_errors,
        }
