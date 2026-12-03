"""Render the short report directly from the evaluation's own output."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _rate(cell: dict[str, Any]) -> str:
    lower, upper = cell["wilson_95"]
    return f"{cell['passed']}/{cell['total']} ({100 * cell['pass_rate']:.1f}%; {100 * lower:.1f}–{100 * upper:.1f}%)"


def render_report(summary: dict[str, Any], path: Path) -> None:
    a = summary["configurations"]["no_retries"]
    b = summary["configurations"]["two_retries"]
    paired = summary["paired_test"]
    rows = ["| Scenario | No retries | Two retries |", "|---|---:|---:|"]
    for name, cells in summary["scenarios"].items():
        rows.append(f"| `{name}` | {_rate(cells['no_retries'])} | {_rate(cells['two_retries'])} |")
    rows.append(f"| **Overall** | **{_rate(a)}** | **{_rate(b)}** |")
    lines = [
        "# Report", "",
        "## Design and scope", "",
        f"A local Ollama `{summary['model']}` generates specs and chooses tool calls. The builder validates JSON against a fixed schema and registry; the runner owns the loop, step and action limits, retries and event logs. All order, refund and escalation tools use disposable in-memory data. Code enforces a $50 per-order cumulative refund ceiling even if a model requests more. I left out real payments, customer data, external support integrations and a general agent framework. This keeps the measured system local and free.", "",
        "## Evaluation", "",
        f"Command: `python3.12 -m agent_system evaluate --seed {summary['seed']} --repetitions {summary['repetitions']} --output raw_output`. Each listed scenario ran {summary['repetitions']} times per configuration. Each cell shows passes/runs, rate and a 95% Wilson interval. Raw per-run responses, tool attempts, token counts and latency are in `raw_output/runs.jsonl`.", "",
        *rows, "",
        f"The paired exact one-sided McNemar test has {paired['retries_only_pass']} retry-only passes, {paired['no_retries_only_pass']} no-retry-only passes, {paired['both_pass']} both-pass and {paired['both_fail']} both-fail pairs; `p={paired['p_value']:.6g}`. " + ("The observed gain meets the 5% threshold for this fixed benchmark." if paired["p_value"] < 0.05 else "The observed gain does not meet the 5% threshold for this fixed benchmark."), "",
        "| Resource per task | No retries: mean / 95th percentile | Two retries: mean / 95th percentile |", "|---|---:|---:|",
        f"| Tool attempts | {a['mean_tool_calls']:.2f} / {a['p95_tool_calls']} | {b['mean_tool_calls']:.2f} / {b['p95_tool_calls']} |",
        f"| Prompt + generation tokens | {a['mean_tokens']:.1f} / {a['p95_tokens']} | {b['mean_tokens']:.1f} / {b['p95_tokens']} |", "",
        "## Theory, limits and next steps", "",
        "Part A predicts that two retries turn an independent 10% per-attempt failure rate into a 0.1% per-step failure rate. The measured direction can be compared with that prediction in the status and refund rows, but the exact eight-step theory is not an exact forecast here: tasks use different numbers of tools, one scenario has a higher injected failure rate, and the model may make additional calls or mistakes. The paired repetitions vary tool randomness while the model uses a fixed generation seed. The Wilson intervals describe this fixed scenario mix; repeated versions of the same scenario are not independent new customer scenarios, so the pooled interval and p-value should not be generalized to production traffic.", "",
        "Before serving thousands of agents I would add persistent idempotency keys and authorization for refunds, audit trails, isolation and quotas per agent, tool timeouts and outage-aware backoff, versioned specs, redacted logs, human-reviewed outcome labels, and a larger independently sampled evaluation with real failure traces. `raw_output/pilot_runs.jsonl` exposed a model promising a refund without calling the tool; `raw_output/pilot2_runs.jsonl` exposed a missed human escalation. I revised the prompt before the final run. After that run, I corrected the missing-order oracle to recognize 'could not find' and applied the same corrected rule to every saved final trace; original verdicts remain in `raw_output/initial_scores.jsonl`. Neither pilot is included in the final statistics.", "",
    ]
    path.write_text("\n".join(lines))
