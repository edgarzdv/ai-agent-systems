"""LLM-generated specs with validation and a fixed registry."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any

from .model import OllamaClient
from .spec import AgentSpec, validate_spec

BUILDER_PROMPT = (
    "Create a JSON agent specification for the user's request. Return only a JSON object "
    "with keys system_prompt, tools, max_steps, retry_policy, refund_ceiling. "
    "Allowed tools: get_order, issue_refund, escalate_to_human. "
    "Choose only relevant tools. max_steps must be 1-8. "
    "retry_policy must be {retries: 2, failure_probability: 0.1}. "
    "The refund ceiling cannot exceed $50. Do not put secrets in the prompt."
)


def build_agent(request: str, model: OllamaClient) -> tuple[AgentSpec, dict[str, Any]]:
    if not request.strip() or len(request) > 4000:
        raise ValueError("request must contain 1-4000 characters")
    messages = [{"role": "system", "content": BUILDER_PROMPT}, {"role": "user", "content": request}]
    start = time.perf_counter()
    response = model.chat(messages, json_mode=True)
    latency = time.perf_counter() - start
    content = response.get("message", {}).get("content", "")
    try:
        spec = validate_spec(json.loads(content))
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"model produced an invalid spec: {exc}") from exc
    event = {
        "type": "builder_model_call", "model": model.model, "messages": messages,
        "response": response.get("message"), "prompt_tokens": response.get("prompt_eval_count", 0),
        "completion_tokens": response.get("eval_count", 0), "latency_seconds": latency,
        "validated_spec": asdict(spec),
    }
    return spec, event
