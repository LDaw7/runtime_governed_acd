"""Run unshielded vs shielded risky autonomous stub experiments."""

from __future__ import annotations

from pathlib import Path

from rgacd.experiments.runner import run_experiment


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    run_experiment(
        root / "configs" / "experiment_unshielded_rl.yaml",
        root / "results" / "shield_ablation_unshielded",
    )
    run_experiment(
        root / "configs" / "experiment_shielded_rl.yaml",
        root / "results" / "shield_ablation_shielded",
    )


if __name__ == "__main__":
    main()

