"""Basic matplotlib plots for MVP experiment outputs."""

from __future__ import annotations

import csv
from pathlib import Path


def plot_summary(csv_path: str | Path, output_dir: str | Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    source = Path(csv_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []

    metric_names = [
        "security.attack_success_rate",
        "security.containment_time",
        "safety.shield_intervention_rate",
        "availability.service_availability_loss",
    ]
    paths: list[Path] = []
    for metric in metric_names:
        labels = [row["run_id"][:18] for row in rows]
        values = [float(row[metric]) for row in rows]
        fig, ax = plt.subplots(figsize=(max(8, len(rows) * 0.55), 4))
        ax.bar(range(len(values)), values)
        ax.set_ylabel(metric)
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, rotation=70, ha="right")
        ax.set_title(metric)
        fig.tight_layout()
        target = output / f"{metric.replace('.', '_')}.png"
        fig.savefig(target, dpi=140)
        plt.close(fig)
        paths.append(target)
    return paths
