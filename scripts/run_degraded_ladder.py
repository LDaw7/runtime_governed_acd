"""Run the MVP matrix across clean and degraded simulation tiers."""

from __future__ import annotations

from pathlib import Path

from rgacd.experiments.runner import run_experiment


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    run_experiment(root / "configs" / "experiment_mvp_matrix.yaml", root / "results" / "mvp_matrix")


if __name__ == "__main__":
    main()

