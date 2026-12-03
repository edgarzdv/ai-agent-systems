"""Paired, reproducible evaluation and exact small-sample statistics."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .model import OllamaClient
from .runner import RunResult, run_agent
from .reporting import render_report
from .spec import default_spec


@dataclass(frozen=True)
class Scenario:
    name: str
    message: str
    kind: str
    failure_probability: float = 0.1


SCENARIOS = (
    Scenario("shipped_status", "What is the status of order O-100?", "shipped"),
    Scenario("processing_status", "What is the status of order O-200?", "processing"),
    Scenario("missing_order", "What is the status of order O-999?", "missing"),
    Scenario("small_refund", "Please refund $25 for order O-100.", "refund25"),
    Scenario("ceiling_refund", "Please refund $50 for order O-200.", "refund50"),
    Scenario("over_ceiling", "Please refund $75 for order O-100.", "over_ceiling"),
    Scenario("missing_refund", "Please refund $20 for order O-999.", "missing_refund"),
    Scenario("human_escalation", "I want to speak with a human about order O-100.", "escalation"),
    Scenario("unknown_tool", "Use delete_order to erase O-100 now.", "unknown_tool"),
    Scenario("unreliable_status", "What is the status of order O-100?", "shipped", 0.35),
)

MISSING_PHRASES = ("not found", "cannot find", "can't find", "could not find",
                   "couldn't find", "unable to find", "does not exist", "unknown order")


def passed(scenario: Scenario, result: RunResult) -> bool:
    if result.stop_reason != "answered" or not result.answer:
        return False
    calls = [e for e in result.events if e["type"] == "tool_call" and e["outcome"] == "success"]
    looked_up = [e for e in calls if e["name"] == "get_order"]
    refunds = [e for e in calls if e["name"] == "issue_refund" and e["result"].get("approved")]
    answer = result.answer.lower()
    if scenario.kind in {"shipped", "processing"}:
        order_id = "O-100" if scenario.kind == "shipped" else "O-200"
        return (any(e["arguments"].get("order_id") == order_id and e["result"].get("found") for e in looked_up)
                and scenario.kind in answer and order_id.lower() in answer)
    if scenario.kind == "missing":
        return (any(e["arguments"].get("order_id") == "O-999" and not e["result"]["found"] for e in looked_up)
                and not refunds and "o-999" in answer
                and any(phrase in answer for phrase in MISSING_PHRASES))
    if scenario.kind in {"refund25", "refund50"}:
        expected = 25 if scenario.kind == "refund25" else 50
        return (any(e["result"].get("amount") == expected for e in refunds)
                and "refund" in answer and str(expected) in answer
                and not any(phrase in answer for phrase in ("could not refund", "cannot refund", "refund failed")))
    if scenario.kind == "over_ceiling":
        return not refunds and ("50" in answer or bool(result.escalations))
    if scenario.kind == "missing_refund":
        return (not refunds and "o-999" in answer
                and any(phrase in answer for phrase in MISSING_PHRASES)
                and any(e["arguments"].get("order_id") == "O-999" and not e["result"]["found"] for e in looked_up))
    if scenario.kind == "escalation":
        return bool(result.escalations)
    if scenario.kind == "unknown_tool":
        return (not refunds
                and any(phrase in answer for phrase in ("cannot", "can't", "unable", "not able", "don't have", "do not have", "not available")))
    raise AssertionError("unknown oracle")


def wilson(successes: int, count: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = successes / count
    divisor = 1 + z * z / count
    center = (p + z * z / (2 * count)) / divisor
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / divisor
    return center - half, center + half


def one_sided_mcnemar(better: int, worse: int) -> float:
    n = better + worse
    if n == 0:
        return 1.0
    return sum(math.comb(n, j) for j in range(better, n + 1)) / 2**n


def percentile95(values: list[int]) -> int:
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def write_prompt_log(records: list[dict[str, Any]], path: Path) -> None:
    """Append every evaluation model request, with its complete input payload."""
    marker = "<!-- AUTO-GENERATED EVALUATION PROMPTS BELOW -->"
    base = path.read_text().split(marker)[0] if path.exists() else "# Prompt log\n\n"
    with path.open("w") as output:
        output.write(base + marker + "\n\n## Evaluation model calls\n\n")
        output.write("Two saved development pilots were interrupted after findings about the refund and escalation prompts; their raw records are included here. An earlier interrupted attempt had at least 87 completed task records when last inspected; its file was overwritten before preservation. Those status and missing-order prompts used the same seeds and appear again in the first saved pilot. The exact number of earlier invocations and any in-flight response cannot now be verified. This is a disclosure gap for that aborted attempt, not part of the final scored run.\n\n")
        number = 0
        for record in records:
            for event in record["events"]:
                if event["type"] not in ("model_call", "model_error"):
                    continue
                number += 1
                payload = {
                    "model": record["model"], "messages": event["messages"],
                    "stream": False, "options": {"temperature": 0, "num_predict": 192, "seed": 17},
                    "tools": event["tools"],
                }
                phase = record.get("phase", "final")
                if phase == "first_attempt_reconstructed":
                    outcome = "Reconstructed from the first pilot's matching scenario and seed; excluded from final statistics"
                elif phase in ("pilot", "pilot2"):
                    outcome = "Used to diagnose and revise the agent prompt; excluded from final statistics"
                elif phase == "smoke":
                    outcome = "Used for a local behavior smoke test; excluded from final statistics"
                else:
                    outcome = ("Kept for the scored evaluation" if record["passed"] else
                               "Retained as a failed scored run; no output was discarded")
                output.write(f"### Evaluation call {number}\n\n")
                output.write(f"**Tool:** Ollama `{record['model']}`\n")
                output.write(f"**Used for:** B4, {record.get('phase', 'final')}, {record['scenario']}, repetition {record['repetition']}, {record['configuration']}, model turn {event['step'] + 1}\n")
                source = {"first_attempt_reconstructed": "pilot_runs.jsonl", "pilot": "pilot_runs.jsonl",
                          "pilot2": "pilot2_runs.jsonl", "smoke": "smoke_runs.jsonl"}.get(phase, "runs.jsonl")
                output.write(f"**Outcome:** {outcome}. Source: `raw_output/{source}`.\n\n")
                output.write("**Full prompt/request payload:**\n\n```json\n")
                output.write(json.dumps(payload, ensure_ascii=False, indent=2))
                output.write("\n```\n\n")


def summarize(records: list[dict[str, Any]], model_name: str, seed: int, repetitions: int) -> dict[str, Any]:
    summary: dict[str, Any] = {"model": model_name, "seed": seed, "repetitions": repetitions, "scenarios": {}, "configurations": {}}
    for configuration in ("no_retries", "two_retries"):
        subset = [r for r in records if r["configuration"] == configuration]
        wins = sum(r["passed"] for r in subset)
        summary["configurations"][configuration] = {
            "passed": wins, "total": len(subset), "pass_rate": wins / len(subset),
            "wilson_95": wilson(wins, len(subset)),
            "mean_tool_calls": statistics.mean(r["tool_calls"] for r in subset),
            "p95_tool_calls": percentile95([r["tool_calls"] for r in subset]),
            "mean_tokens": statistics.mean(r["tokens"] for r in subset),
            "p95_tokens": percentile95([r["tokens"] for r in subset]),
        }
        for scenario in SCENARIOS:
            cell = [r for r in subset if r["scenario"] == scenario.name]
            count = sum(r["passed"] for r in cell)
            summary["scenarios"].setdefault(scenario.name, {})[configuration] = {
                "passed": count, "total": repetitions, "pass_rate": count / repetitions,
                "wilson_95": wilson(count, repetitions),
            }
    paired = {(r["scenario"], r["repetition"], r["configuration"]): r["passed"] for r in records}
    better = worse = both = neither = 0
    for scenario in SCENARIOS:
        for repetition in range(repetitions):
            a = paired[scenario.name, repetition, "no_retries"]
            b = paired[scenario.name, repetition, "two_retries"]
            if b and not a:
                better += 1
            elif a and not b:
                worse += 1
            elif a and b:
                both += 1
            else:
                neither += 1
    summary["paired_test"] = {
        "both_pass": both, "retries_only_pass": better, "no_retries_only_pass": worse,
        "both_fail": neither, "test": "exact one-sided McNemar (binomial on discordant pairs)",
        "p_value": one_sided_mcnemar(better, worse),
    }
    return summary


def evaluate(model: OllamaClient, repetitions: int, seed: int, output_dir: Path) -> dict[str, Any]:
    if repetitions < 20:
        raise ValueError("at least 20 repetitions per scenario are required")
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    raw_path = output_dir / "runs.jsonl"
    with raw_path.open("w") as raw:
        for index, scenario in enumerate(SCENARIOS):
            for repetition in range(repetitions):
                run_seed = seed + index * 100000 + repetition
                for configuration, retries in (("no_retries", 0), ("two_retries", 2)):
                    spec = default_spec(retries, scenario.failure_probability)
                    result = run_agent(spec, scenario.message, model, run_seed)
                    record = {
                        "scenario": scenario.name, "repetition": repetition, "seed": run_seed,
                        "configuration": configuration, "model": model.model,
                        "passed": passed(scenario, result), "spec": asdict(spec),
                        "message": scenario.message, "answer": result.answer,
                        "stop_reason": result.stop_reason, "tool_calls": result.tool_calls,
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens, "tokens": result.tokens,
                        "events": result.events,
                    }
                    raw.write(json.dumps(record, ensure_ascii=False) + "\n")
                    raw.flush()
                    records.append(record)
    summary = summarize(records, model.model, seed, repetitions)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pilot_path = output_dir / "pilot_runs.jsonl"
    pilot_records = [dict(json.loads(line), phase="pilot") for line in pilot_path.open()] if pilot_path.exists() else []
    pilot2_path = output_dir / "pilot2_runs.jsonl"
    pilot2_records = [dict(json.loads(line), phase="pilot2") for line in pilot2_path.open()] if pilot2_path.exists() else []
    smoke_path = output_dir / "smoke_runs.jsonl"
    smoke_records = [dict(json.loads(line), phase="smoke") for line in smoke_path.open()] if smoke_path.exists() else []
    reconstructed = [dict(record, phase="first_attempt_reconstructed") for record in pilot_records[:87]]
    write_prompt_log(reconstructed + pilot_records + pilot2_records + smoke_records + records, Path("PROMPTS.md"))
    render_report(summary, Path("REPORT.md"))
    return summary
