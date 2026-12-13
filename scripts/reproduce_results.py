"""Run all six seeded case studies and write their concise reproducibility record."""

import argparse
import json
from pathlib import Path
import numpy as np
from cml.experiments import EXPERIMENTS, jsonable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/experiment_summary.json"))
    args = parser.parse_args()
    results = {name: fn(seed=args.seed) for name, fn in EXPERIMENTS.items()}
    t, p, a = results["tracking"], results["parameter-estimation"], results["resource-allocation"]
    q, b = results["queue-capacity"], results["bandits"]
    joint = p["joint"]
    selection = results["classification"]["selection"]
    summary = {
        "seed": args.seed,
        "tracking": {"raw_rmse": t["raw_rmse"], "filtered_rmse": t["filtered_rmse"]},
        "parameter_estimation": {
            "true_rate": p["true_rate"],
            "estimated_rate": p["estimated_rate"],
        },
        "allocation": {
            "fractional_value": a["fractional_value"],
            "integer_value": a["integer_value"],
            "selected": a["selected"],
        },
        "classification": results["classification"]["metrics"],
        "joint_decay": {
            "truth": joint["truth"],
            "parameter_interval": joint["parameter_interval"],
            "train_count": joint["train"].sum(),
            "test_count": (~joint["train"]).sum(),
            "designs": joint["designs"],
            "grid_study": joint["grid_study"],
            "scenarios": {
                name: {
                    k: case[k]
                    for k in ("parameters", "train_rmse", "test_rmse", "test_mean_residual")
                }
                for name, case in joint["scenarios"].items()
            },
        },
        "classifier_selection": {
            k: selection[k] for k in ("selected", "cv_brier", "test_brier", "test_accuracy")
        },
        "queue_capacity": {
            key: q[key] for key in ["service_rates", "mean_wait", "replication_se", "theory_wait"]
        },
        "bandits": {name: metrics["final_mean"] for name, metrics in b["results"].items()},
        "bandit_mean_mcse": {
            name: np.std(metrics["final_regret"], ddof=1) / np.sqrt(b["repeats"])
            for name, metrics in b["results"].items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(jsonable(summary), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
