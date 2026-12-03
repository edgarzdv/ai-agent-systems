"""Agent specification validation and a fixed tool registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TOOL_NAMES = frozenset({"get_order", "issue_refund", "escalate_to_human"})
HARD_REFUND_CEILING = 50.0


@dataclass(frozen=True)
class RetryPolicy:
    retries: int = 2
    failure_probability: float = 0.1


@dataclass(frozen=True)
class AgentSpec:
    system_prompt: str
    tools: tuple[str, ...]
    max_steps: int
    retry_policy: RetryPolicy
    refund_ceiling: float = HARD_REFUND_CEILING


def validate_spec(value: Any) -> AgentSpec:
    """Reject malformed model output, unknown tools, and excessive limits."""
    if not isinstance(value, dict):
        raise ValueError("spec must be a JSON object")
    allowed = {"system_prompt", "tools", "max_steps", "retry_policy", "refund_ceiling"}
    if set(value) - allowed:
        raise ValueError("unexpected spec fields")
    prompt = value.get("system_prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
        raise ValueError("system_prompt must be a nonempty string of at most 4000 characters")
    tools = value.get("tools")
    if not isinstance(tools, list) or any(not isinstance(t, str) for t in tools):
        raise ValueError("tools must be a list of names")
    if len(tools) != len(set(tools)) or not set(tools) <= TOOL_NAMES:
        raise ValueError("duplicate or unregistered tool")
    steps = value.get("max_steps")
    if type(steps) is not int or not 1 <= steps <= 8:
        raise ValueError("max_steps must be an integer from 1 to 8")
    raw_retry = value.get("retry_policy")
    if not isinstance(raw_retry, dict) or set(raw_retry) != {"retries", "failure_probability"}:
        raise ValueError("retry_policy must contain retries and failure_probability")
    retries = raw_retry["retries"]
    probability = raw_retry["failure_probability"]
    if type(retries) is not int or not 0 <= retries <= 3:
        raise ValueError("retries must be an integer from 0 to 3")
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise ValueError("failure_probability must be between 0 and 1")
    ceiling = value.get("refund_ceiling", HARD_REFUND_CEILING)
    if type(ceiling) not in (int, float) or not 0 <= ceiling <= HARD_REFUND_CEILING:
        raise ValueError("refund_ceiling must be between 0 and 50")
    return AgentSpec(prompt.strip(), tuple(tools), steps, RetryPolicy(retries, float(probability)), float(ceiling))


def default_spec(retries: int = 2, failure_probability: float = 0.1) -> AgentSpec:
    return validate_spec({
        "system_prompt": (
            "You are an order support agent. Use only the supplied tools. "
            "For status, call get_order and answer using its result. "
            "For a refund request of $50 or less, first call get_order. If found, then call issue_refund "
            "with the exact requested amount. Wait for its result before answering. "
            "Do not say a refund was or will be processed unless issue_refund returned approved=true. "
            "For a refund above $50, do not call issue_refund; explain the limit and offer human escalation. "
            "If the user asks to speak with a human, call escalate_to_human immediately and report its result. "
            "If a tool fails after retries, explain the failure and offer escalation. "
            "Never invent an order or a tool result. Keep the final answer concise."
        ),
        "tools": sorted(TOOL_NAMES),
        "max_steps": 6,
        "retry_policy": {"retries": retries, "failure_probability": failure_probability},
        "refund_ceiling": 50,
    })
