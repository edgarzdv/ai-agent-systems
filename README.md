# AI Agent Systems Engineer take-home

Python 3.11+ standard-library implementation of a local LLM agent builder, an explicit tool runner, unreliable mock tools and a paired evaluation. No paid API or Python packages are required. The evaluation uses a real local `qwen3:4b-instruct` model through Ollama; the model's decisions are not scripted.

## Setup and run

1. Install [Ollama](https://ollama.com/download) and run `ollama serve` in a separate terminal (or start its service).
2. Pull the free local model: `ollama pull qwen3:4b-instruct`.
3. From this repository, run **one command for the complete evaluation**:

   ```sh
   python3.12 -m agent_system evaluate --seed 1729 --repetitions 20 --output raw_output
   ```

`python3.11` or a newer Python executable also works. The command writes every raw run to `raw_output/runs.jsonl`, aggregate statistics to `raw_output/summary.json`, a two-page `REPORT.md`, and a `PROMPTS.md` with every final and saved pilot evaluation request. It evaluates each of 10 scenarios 20 times under both retry configurations (400 tasks). Because this runs a local model, elapsed time depends on hardware. Use `python3.12 -m unittest discover -s tests -v` for unit tests.

The submitted final traces were rescored once after a missing-order phrase was omitted from the oracle. No model calls were rerun or selected during this correction. `raw_output/initial_scores.jsonl` preserves the earlier verdicts; `raw_output/runs.jsonl` and `summary.json` contain the corrected verdicts. `PROMPTS.md` discloses the saved pilots and an earlier interrupted-log gap.

## Other entry points

```sh
python3.12 -m agent_system build 'I need an agent that answers order status and can issue refunds up to $50.'
python3.12 -m agent_system run 'What is the status of order O-100?'
```

The builder saves its full model call and validated JSON to `raw_output/builder.json`. The runner's JSON output includes every model call, tool attempt, arguments, result, token count and latency. The runner accepts only validated tool names from a fixed registry. The `issue_refund` mock enforces a $50 ceiling in code, including cumulative refunds on one order within a task. The mock stores orders and escalations only in memory, and its seeded failures occur before side effects.

## Design and interpretation

`agent_system/spec.py` validates LLM-generated specs with explicit checks equivalent to the published `agent_system/spec.schema.json` (no general JSON Schema package); `builder.py` requests JSON from the model; `runner.py` implements the loop; `tools.py` owns in-memory state; `evaluation.py` owns scenario oracles and statistics. The runner's `max_steps` limits both model turns and total requested tool actions, and `retries` applies only to transient tool failures. The two configurations use the same scenario and tool-failure seed per pair, then compare outcomes with a one-sided exact McNemar test. Pass rates use Wilson intervals. Tool-call counts include failed attempts; token counts sum Ollama prompt and generation tokens.

The 20 repetitions within one scenario do **not** create 20 independent scenario types. The pooled interval is descriptive for this fixed scenario mix; it should not be read as a population-wide quality claim. A sample of many independently chosen real customer tasks would be needed for that.

## Safety and limits

Only local mock data is used. There is no live order, refund or human-support integration. Provider and model errors are recorded, and the refund limit remains enforced even when a model requests an invalid amount. Production use would need authentication, authorization, persistent idempotency keys, audited money movement, rate limiting, privacy controls and a broader human-reviewed evaluation.
