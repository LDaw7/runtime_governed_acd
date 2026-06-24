"""Run local clean-simulation baseline experiments."""

from __future__ import annotations

from pathlib import Path

from rgacd.experiments.runner import run_experiment


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config = root / "configs" / "experiment_clean_baselines.yaml"
    run_experiment(config, root / "results" / "clean_baselines")


if __name__ == "__main__":
    main()
