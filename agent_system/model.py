"""Minimal client for Ollama's local chat API; no provider SDK required."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_order": {
        "description": "Look up an order by its exact ID. Use this before answering order questions.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
    },
    "issue_refund": {
        "description": "Issue a refund on an existing order. The application enforces a maximum of $50.",
        "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}}, "required": ["order_id", "amount"]},
    },
    "escalate_to_human": {
        "description": "Create a human support escalation with a reason.",
        "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]},
    },
}


def tool_definitions(names: tuple[str, ...]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": name, **TOOL_SCHEMAS[name]}} for name in names]


class OllamaClient:
    def __init__(self, model: str = "qwen3:4b-instruct", base_url: str = "http://127.0.0.1:11434", timeout: int = 120):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             json_mode: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": 0, "num_predict": 192, "seed": 17},
        }
        if tools is not None:
            payload["tools"] = tools
        if json_mode:
            payload["format"] = "json"
        request = urllib.request.Request(
            self.base_url + "/api/chat", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"local model request failed: {exc}") from exc
