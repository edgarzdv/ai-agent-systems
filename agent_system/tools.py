"""Seeded, in-memory mock tools. Failures happen before side effects."""

from __future__ import annotations

import random
from typing import Any

from .spec import HARD_REFUND_CEILING


class TransientToolError(Exception):
    pass


class ToolValidationError(Exception):
    pass


class MockTools:
    def __init__(self, seed: int, failure_probability: float):
        self.rng = random.Random(seed)
        self.failure_probability = failure_probability
        self.orders: dict[str, dict[str, Any]] = {
            "O-100": {"order_id": "O-100", "status": "shipped", "total": 120.0, "refunded": 0.0},
            "O-200": {"order_id": "O-200", "status": "processing", "total": 80.0, "refunded": 0.0},
        }
        self.escalations: list[str] = []

    def call(self, name: str, args: dict[str, Any], ceiling: float) -> dict[str, Any]:
        ceiling = min(ceiling, HARD_REFUND_CEILING)
        if name == "get_order":
            if set(args) != {"order_id"} or not isinstance(args["order_id"], str):
                raise ToolValidationError("get_order requires a string order_id")
        elif name == "issue_refund":
            if set(args) != {"order_id", "amount"} or not isinstance(args["order_id"], str):
                raise ToolValidationError("issue_refund requires order_id and amount")
            amount = args["amount"]
            if type(amount) not in (int, float) or not 0 < amount <= ceiling:
                raise ToolValidationError(f"refund must be greater than zero and at most ${ceiling:g}")
        elif name == "escalate_to_human":
            if set(args) != {"reason"} or not isinstance(args["reason"], str) or not args["reason"].strip():
                raise ToolValidationError("escalation requires a nonempty reason")
        else:
            raise ToolValidationError("unregistered tool")

        if self.rng.random() < self.failure_probability:
            raise TransientToolError(f"transient {name} failure")
        if name == "get_order":
            order = self.orders.get(args["order_id"])
            return {"found": order is not None, "order": dict(order) if order else None}
        if name == "issue_refund":
            order = self.orders.get(args["order_id"])
            if order is None:
                return {"approved": False, "reason": "order not found"}
            amount = float(args["amount"])
            if order["refunded"] + amount > ceiling:
                return {"approved": False, "reason": "cumulative refund ceiling exceeded"}
            if amount > order["total"] - order["refunded"]:
                return {"approved": False, "reason": "amount exceeds remaining order value"}
            order["refunded"] += amount
            return {"approved": True, "order_id": order["order_id"], "amount": amount}
        self.escalations.append(args["reason"])
        return {"escalated": True, "reference": f"H-{len(self.escalations)}"}
