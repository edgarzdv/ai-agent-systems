"""Explicit tool loop with validation, retries, and complete event logging."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from .model import OllamaClient, tool_definitions
from .spec import AgentSpec, TOOL_NAMES, validate_spec
from .tools import MockTools, ToolValidationError, TransientToolError


@dataclass
class RunResult:
    answer: str
    stop_reason: str
    events: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    escalations: list[str] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def run_agent(spec: AgentSpec, user_message: str, model: OllamaClient, seed: int) -> RunResult:
    # Public callers can construct AgentSpec directly, so validate again at the trust boundary.
    spec = validate_spec({**asdict(spec), "tools": list(spec.tools)})
    tools = MockTools(seed, spec.retry_policy.failure_probability)
    result = RunResult(answer="", stop_reason="limit")
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": spec.system_prompt},
        {"role": "user", "content": user_message},
    ]
    definitions = tool_definitions(spec.tools)
    refunded: dict[tuple[str, float], dict[str, Any]] = {}
    requested_actions = 0
    for step in range(spec.max_steps):
        start = time.perf_counter()
        try:
            response = model.chat(messages, definitions)
        except RuntimeError as exc:
            result.events.append({"type": "model_error", "step": step,
                                  "model": model.model, "messages": json.loads(json.dumps(messages)),
                                  "tools": definitions, "error": str(exc),
                                  "prompt_tokens": 0, "completion_tokens": 0,
                                  "latency_seconds": time.perf_counter() - start})
            result.answer, result.stop_reason = "The assistant is temporarily unavailable.", "model_error"
            break
        message = response.get("message", {})
        result.prompt_tokens += response.get("prompt_eval_count", 0)
        result.completion_tokens += response.get("eval_count", 0)
        result.events.append({
            "type": "model_call", "step": step, "model": model.model,
            "messages": json.loads(json.dumps(messages)), "tools": definitions,
            "response": message, "prompt_tokens": response.get("prompt_eval_count", 0),
            "completion_tokens": response.get("eval_count", 0),
            "latency_seconds": time.perf_counter() - start,
        })
        calls = message.get("tool_calls") or []
        if not calls:
            result.answer = str(message.get("content", "")).strip()
            result.stop_reason = "answered" if result.answer else "empty_answer"
            break
        messages.append({"role": "assistant", "content": message.get("content", ""), "tool_calls": calls})
        for call in calls:
            function = call.get("function", {})
            name = function.get("name", "")
            args = function.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            requested_actions += 1
            if requested_actions > spec.max_steps:
                output = {"error": "tool action limit reached"}
                result.events.append({"type": "tool_limit", "step": step, "name": name,
                                      "arguments": args, "result": output})
            elif name not in TOOL_NAMES or name not in spec.tools or not isinstance(args, dict):
                output = {"error": "tool unavailable or malformed arguments"}
                result.events.append({"type": "tool_rejected", "step": step, "name": name, "arguments": args, "result": output})
            else:
                key = (str(args.get("order_id", "")), float(args.get("amount", 0))) if name == "issue_refund" and type(args.get("amount")) in (int, float) else None
                if key is not None and key in refunded:
                    output = refunded[key]
                    result.events.append({"type": "tool_deduplicated", "step": step, "name": name, "arguments": args, "result": output})
                else:
                    output = {"error": "tool not attempted"}
                    for attempt in range(spec.retry_policy.retries + 1):
                        started = time.perf_counter()
                        result.tool_calls += 1
                        try:
                            output = tools.call(name, args, spec.refund_ceiling)
                            outcome = "success"
                        except TransientToolError as exc:
                            output, outcome = {"error": str(exc), "transient": True}, "transient_failure"
                        except ToolValidationError as exc:
                            output, outcome = {"error": str(exc), "transient": False}, "validation_failure"
                        result.events.append({
                            "type": "tool_call", "step": step, "attempt": attempt + 1,
                            "name": name, "arguments": args, "result": output,
                            "outcome": outcome, "latency_seconds": time.perf_counter() - started,
                        })
                        if outcome != "transient_failure":
                            break
                    if key is not None and output.get("approved"):
                        refunded[key] = output
            messages.append({"role": "tool", "tool_name": name, "content": json.dumps(output)})
    else:
        result.answer = "I could not finish within the step limit. Please contact support."
    result.orders = tools.orders
    result.escalations = tools.escalations
    return result
