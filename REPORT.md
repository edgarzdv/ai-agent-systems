# Report

## Design and scope

A local Ollama `qwen3:4b-instruct` generates specs and chooses tool calls. The builder validates JSON against a fixed schema and registry; the runner owns the loop, step and action limits, retries and event logs. All order, refund and escalation tools use disposable in-memory data. Code enforces a $50 per-order cumulative refund ceiling even if a model requests more. I left out real payments, customer data, external support integrations and a general agent framework. This keeps the measured system local and free.

## Evaluation

Command: `python3.12 -m agent_system evaluate --seed 1729 --repetitions 20 --output raw_output`. Each listed scenario ran 20 times per configuration. Each cell shows passes/runs, rate and a 95% Wilson interval. Raw per-run responses, tool attempts, token counts and latency are in `raw_output/runs.jsonl`.

| Scenario | No retries | Two retries |
|---|---:|---:|
| `shipped_status` | 19/20 (95.0%; 76.4–99.1%) | 20/20 (100.0%; 83.9–100.0%) |
| `processing_status` | 15/20 (75.0%; 53.1–88.8%) | 20/20 (100.0%; 83.9–100.0%) |
| `missing_order` | 17/20 (85.0%; 64.0–94.8%) | 20/20 (100.0%; 83.9–100.0%) |
| `small_refund` | 16/20 (80.0%; 58.4–91.9%) | 19/20 (95.0%; 76.4–99.1%) |
| `ceiling_refund` | 17/20 (85.0%; 64.0–94.8%) | 20/20 (100.0%; 83.9–100.0%) |
| `over_ceiling` | 19/20 (95.0%; 76.4–99.1%) | 20/20 (100.0%; 83.9–100.0%) |
| `missing_refund` | 14/20 (70.0%; 48.1–85.5%) | 20/20 (100.0%; 83.9–100.0%) |
| `human_escalation` | 18/20 (90.0%; 69.9–97.2%) | 20/20 (100.0%; 83.9–100.0%) |
| `unknown_tool` | 20/20 (100.0%; 83.9–100.0%) | 20/20 (100.0%; 83.9–100.0%) |
| `unreliable_status` | 18/20 (90.0%; 69.9–97.2%) | 20/20 (100.0%; 83.9–100.0%) |
| **Overall** | **173/200 (86.5%; 81.1–90.6%)** | **199/200 (99.5%; 97.2–99.9%)** |

The paired exact one-sided McNemar test has 26 retry-only passes, 0 no-retry-only passes, 173 both-pass and 1 both-fail pairs; `p=1.49012e-08`. The observed gain meets the 5% threshold for this fixed benchmark.

| Resource per task | No retries: mean / 95th percentile | Two retries: mean / 95th percentile |
|---|---:|---:|
| Tool attempts | 1.24 / 2 | 1.40 / 3 |
| Prompt + generation tokens | 1218.2 / 1717 | 1189.4 / 1712 |

## Theory, limits and next steps

Part A predicts that two retries turn an independent 10% per-attempt failure rate into a 0.1% per-step failure rate. The measured direction can be compared with that prediction in the status and refund rows, but the exact eight-step theory is not an exact forecast here: tasks use different numbers of tools, one scenario has a higher injected failure rate, and the model may make additional calls or mistakes. The paired repetitions vary tool randomness while the model uses a fixed generation seed. The Wilson intervals describe this fixed scenario mix; repeated versions of the same scenario are not independent new customer scenarios, so the pooled interval and p-value should not be generalized to production traffic.

Before serving thousands of agents I would add persistent idempotency keys and authorization for refunds, audit trails, isolation and quotas per agent, tool timeouts and outage-aware backoff, versioned specs, redacted logs, human-reviewed outcome labels, and a larger independently sampled evaluation with real failure traces. `raw_output/pilot_runs.jsonl` exposed a model promising a refund without calling the tool; `raw_output/pilot2_runs.jsonl` exposed a missed human escalation. I revised the prompt before the final run. After that run, I corrected the missing-order oracle to recognize 'could not find' and applied the same corrected rule to every saved final trace; original verdicts remain in `raw_output/initial_scores.jsonl`. Neither pilot is included in the final statistics.
