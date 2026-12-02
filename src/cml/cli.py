"""Run bundled experiments: cml list / cml run tracking --output results.json."""

import argparse
import json
from pathlib import Path
from .experiments import EXPERIMENTS, jsonable


def main():
    parser = argparse.ArgumentParser(description="Computational Methods Lab experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list available cross-topic experiments")
    run = sub.add_parser("run", help="run an experiment, or all six")
    run.add_argument("name", choices=[*EXPERIMENTS, "all"])
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--output", type=Path, help="JSON destination; defaults to stdout")
    args = parser.parse_args()
    if args.command == "list":
        for name, function in EXPERIMENTS.items():
            print(f"{name}: {function.__doc__}")
        return
    names = list(EXPERIMENTS) if args.name == "all" else [args.name]
    results = {name: EXPERIMENTS[name](seed=args.seed) for name in names}
    text = json.dumps(jsonable(results), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"Saved {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
