"""Reproduce the controlled experiments used in the notebooks, using only core dependencies."""

import argparse
import json
from pathlib import Path

from cml import studies
from cml.experiments import classifier_replications, jsonable
from cml.inverse import decay_replications


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["fast", "extended"], default="fast")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/numerical_studies.json"))
    args = parser.parse_args()
    long = args.profile == "extended"
    seed = args.seed
    results = {
        "profile": args.profile,
        "seed": seed,
        "conditioning": studies.conditioning_study(),
        "orthogonality": studies.orthogonality_study(),
        "mesh": studies.mesh_study(),
        "differences": studies.difference_study(),
        "scaling": studies.scaling_study(),
        "monte_carlo": studies.monte_carlo_study(seed, 256 if long else 32),
        "mixing": studies.mixing_study(seed, 12 if long else 4, 8000 if long else 1800),
        "clustering": studies.clustering_study(seed, 30 if long else 6, 12 if long else 5),
        "inverse": decay_replications(seed, 200 if long else 24),
        "classification": classifier_replications(seed, 80 if long else 12),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(jsonable(results), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {args.profile} profile to {args.output}")


if __name__ == "__main__":
    main()
