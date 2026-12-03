import unittest
import json

from agent_system.builder import build_agent
from agent_system.evaluation import SCENARIOS, one_sided_mcnemar, passed, wilson
from agent_system.runner import RunResult, run_agent
from agent_system.spec import default_spec, validate_spec
from agent_system.tools import MockTools, ToolValidationError


class ScriptedModel:
    model = "scripted-test"

    def __init__(self, replies):
        self.replies = iter(replies)

    def chat(self, messages, tools):
        return {"message": next(self.replies), "prompt_eval_count": 2, "eval_count": 3}


def tool_call(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}]}


class SystemTests(unittest.TestCase):
    def test_unknown_tool_rejected_by_spec(self):
        value = {
            "system_prompt": "test", "tools": ["delete_order"], "max_steps": 3,
            "retry_policy": {"retries": 2, "failure_probability": 0.1},
        }
        with self.assertRaises(ValueError):
            validate_spec(value)

    def test_builder_rejects_model_hallucinated_tool(self):
        class BuilderModel:
            model = "scripted-test"

            def chat(self, messages, json_mode=False):
                return {"message": {"content": json.dumps({
                    "system_prompt": "test", "tools": ["delete_order"], "max_steps": 3,
                    "retry_policy": {"retries": 2, "failure_probability": 0.1},
                })}}

        with self.assertRaisesRegex(ValueError, "unregistered tool"):
            build_agent("delete orders", BuilderModel())

    def test_refund_ceiling_enforced_in_tool(self):
        tools = MockTools(1, 0)
        with self.assertRaises(ToolValidationError):
            tools.call("issue_refund", {"order_id": "O-100", "amount": 75}, 50)
        with self.assertRaises(ToolValidationError):
            tools.call("issue_refund", {"order_id": "O-100", "amount": 75}, 100)
        self.assertEqual(tools.orders["O-100"]["refunded"], 0)

    def test_cumulative_refund_ceiling(self):
        tools = MockTools(1, 0)
        self.assertTrue(tools.call("issue_refund", {"order_id": "O-100", "amount": 30}, 50)["approved"])
        self.assertFalse(tools.call("issue_refund", {"order_id": "O-100", "amount": 25}, 50)["approved"])
        self.assertEqual(tools.orders["O-100"]["refunded"], 30)

    def test_runner_retries_and_records_attempts(self):
        model = ScriptedModel([tool_call("get_order", {"order_id": "O-100"}), {"role": "assistant", "content": "shipped"}])
        result = run_agent(default_spec(), "status O-100", model, 123)
        self.assertEqual(result.answer, "shipped")
        self.assertEqual(result.tool_calls, 3)  # seeded failures twice, then success
        self.assertEqual([e["outcome"] for e in result.events if e["type"] == "tool_call"],
                         ["transient_failure", "transient_failure", "success"])
        self.assertEqual(result.tokens, 10)

    def test_runner_rejects_unregistered_call(self):
        model = ScriptedModel([tool_call("delete_order", {"order_id": "O-100"}), {"role": "assistant", "content": "Cannot do that."}])
        result = run_agent(default_spec(), "delete", model, 1)
        self.assertEqual(result.tool_calls, 0)
        self.assertEqual(result.orders["O-100"]["refunded"], 0)
        self.assertTrue(any(e["type"] == "tool_rejected" for e in result.events))

    def test_runner_revalidates_direct_spec(self):
        from agent_system.spec import AgentSpec, RetryPolicy
        spec = AgentSpec("test", ("issue_refund",), 2, RetryPolicy(0, 0), 100)
        with self.assertRaises(ValueError):
            run_agent(spec, "refund", ScriptedModel([]), 1)

    def test_many_tool_calls_cannot_bypass_step_budget(self):
        from agent_system.spec import AgentSpec, RetryPolicy
        spec = AgentSpec("test", ("get_order",), 1, RetryPolicy(0, 0), 50)
        message = {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_order", "arguments": {"order_id": "O-100"}}}
            for _ in range(5)
        ]}
        result = run_agent(spec, "status", ScriptedModel([message]), 1)
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual(sum(e["type"] == "tool_limit" for e in result.events), 4)

    def test_statistics(self):
        self.assertAlmostEqual(one_sided_mcnemar(7, 2), 46 / 512)
        lo, hi = wilson(0, 20)
        self.assertEqual(lo, 0)
        self.assertGreater(hi, 0)

    def test_status_oracle_rejects_wrong_order_lookup(self):
        event = {"type": "tool_call", "outcome": "success", "name": "get_order",
                 "arguments": {"order_id": "O-200"},
                 "result": {"found": True, "order": {"order_id": "O-200", "status": "processing"}}}
        result = RunResult("Order O-100 is shipped.", "answered", events=[event])
        self.assertFalse(passed(SCENARIOS[0], result))

    def test_missing_oracle_rejects_false_status_claim(self):
        event = {"type": "tool_call", "outcome": "success", "name": "get_order",
                 "arguments": {"order_id": "O-999"}, "result": {"found": False, "order": None}}
        result = RunResult("Order O-999 is shipped.", "answered", events=[event])
        self.assertFalse(passed(SCENARIOS[2], result))


if __name__ == "__main__":
    unittest.main()
