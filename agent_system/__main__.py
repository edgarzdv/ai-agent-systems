"""One-command evaluation, plus builder and single-run demos."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .builder import build_agent
from .evaluation import evaluate
from .model import OllamaClient
from .runner import run_agent
from .spec import default_spec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("evaluate", "build", "run"))
    parser.add_argument("text", nargs="?")
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("raw_output"))
    args = parser.parse_args()
    model = OllamaClient(args.model)
    if args.command == "evaluate":
        summary = evaluate(model, args.repetitions, args.seed, args.output)
        print(json.dumps(summary, indent=2))
    elif args.command == "build":
        if not args.text:
            parser.error("build requires a free-text request")
        spec, event = build_agent(args.text, model)
        print(json.dumps(asdict(spec), indent=2))
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "builder.json").write_text(json.dumps(event, indent=2) + "\n")
    else:
        if not args.text:
            parser.error("run requires a user message")
        result = run_agent(default_spec(), args.text, model, args.seed)
        print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
