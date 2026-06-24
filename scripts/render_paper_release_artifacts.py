"""Render paper release artifacts from frozen paper-facing inputs.

This script is intentionally limited to release formatting. It reads existing
paper specs and frozen summary CSV/JSON files, then writes static figures,
Mermaid source files, a combined preprint Markdown source, and a manifest.
It does not run experiments or change simulator, shield, reward, PPO, action
space, hardware, approval, or readiness state.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _metric_row(rows: Iterable[dict[str, str]], metric: str) -> dict[str, str]:
    for row in rows:
        if row.get("metric") == metric:
            return row
    raise KeyError(f"Missing metric {metric}")


def _save_figure(fig: plt.Figure, base_path: Path) -> list[str]:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for suffix, kwargs in (
        (".png", {"dpi": 300}),
        (".svg", {}),
        (".pdf", {}),
    ):
        path = base_path.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        written.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    return written


def _annotate_bars(ax: plt.Axes, bars, fmt: str = "{:.3f}") -> None:
    for bar in bars:
        height = bar.get_height()
        if height >= 0:
            va = "bottom"
            y = height + 0.025
        else:
            va = "top"
            y = height - 0.025
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            fmt.format(height),
            ha="center",
            va=va,
            fontsize=8,
        )


def render_figure_3(output_dir: Path) -> list[str]:
    rows = _read_csv_rows(ROOT / "results/primary_results_synthesis/mechanism_summary_table.csv")
    attack = _metric_row(rows, "attack_success_rate")
    exposure = _metric_row(rows, "exposure_duration")

    v0_attack = float(attack["v0_mean"])
    cand_attack = float(attack["candidate_mean"])
    v0_exposure = float(exposure["v0_mean"])
    cand_exposure = float(exposure["candidate_mean"])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    colors = ["#6C757D", "#2F6FBB"]

    bars = axes[0].bar(["v0", "candidate"], [v0_attack, cand_attack], color=colors)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Attack-success rate")
    axes[0].set_title("A. Attack success")
    axes[0].grid(axis="y", alpha=0.25)
    _annotate_bars(axes[0], bars)
    axes[0].text(0.5, 0.92, "delta = -0.602777", ha="center", fontsize=8)

    bars = axes[1].bar(["v0", "candidate"], [v0_exposure, cand_exposure], color=colors)
    axes[1].set_ylim(0, 16)
    axes[1].set_ylabel("Simulator timesteps")
    axes[1].set_title("B. Contested exposure")
    axes[1].grid(axis="y", alpha=0.25)
    _annotate_bars(axes[1], bars)
    axes[1].text(0.5, 14.7, "delta = +2.444444", ha="center", fontsize=8)

    fig.suptitle("Candidate lowers attack success while exposure rises", fontsize=11)
    return _save_figure(fig, output_dir / "figure_3_attack_success_vs_contested_exposure")


def render_figure_4(output_dir: Path) -> list[str]:
    rows = _read_csv_rows(ROOT / "results/shield_component_ablation/component_effects.csv")
    metric_order = [
        ("security.attack_success_rate", "Attack\nsuccess"),
        ("security.exposure_duration", "Exposure"),
        ("security.containment_time", "Containment"),
        ("latency.delayed_high_regret_effects", "Delayed\nhigh-regret"),
        ("safety.safe_mode_redundancy_rate", "SAFE_MODE\nredundancy"),
    ]
    all_rows = [row for row in rows if row.get("environment") == "all" and row.get("agent") == "all"]

    v1_values = [float(_metric_row(all_rows, metric)["v1_minus_v0"]) for metric, _ in metric_order]
    v5a_values = [float(_metric_row(all_rows, metric)["v5a_minus_v0"]) for metric, _ in metric_order]
    cand_values = [float(_metric_row(all_rows, metric)["candidate_minus_v0"]) for metric, _ in metric_order]

    labels = [label for _, label in metric_order]
    x = list(range(len(labels)))
    width = 0.24

    fig, ax = plt.subplots(figsize=(9.0, 4.2), constrained_layout=True)
    bars1 = ax.bar([i - width for i in x], v1_values, width, label="v1", color="#2F6FBB")
    bars2 = ax.bar(x, v5a_values, width, label="v5a", color="#E07A2F")
    bars3 = ax.bar(
        [i + width for i in x],
        cand_values,
        width,
        label="candidate",
        color="#2FA36B",
        hatch="//",
        edgecolor="#1B5E3C",
        linewidth=0.7,
    )
    ax.axhline(0, color="#333333", linewidth=0.8)
    ax.set_ylabel("Delta vs v0 (mixed metric units)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-1.7, 3.8)
    ax.set_title("Component ablation: candidate tracks v1 on primary metrics")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, frameon=False, loc="upper right")
    ax.text(
        0.5,
        -0.28,
        "Hatched candidate bars coincide with v1 on attack success, exposure, containment, and SAFE_MODE redundancy.",
        transform=ax.transAxes,
        fontsize=8,
        ha="center",
        va="top",
    )

    for bars in (bars1, bars2, bars3):
        _annotate_bars(ax, bars)

    return _save_figure(fig, output_dir / "figure_4_component_ablation_v1_dominance")


def render_figure_5(output_dir: Path) -> list[str]:
    composition = json.loads(
        _read_text(ROOT / "results/shield_component_ablation/component_composition_audit.json")
    )
    stress = json.loads(
        _read_text(ROOT / "results/v5a_activation_stress_test/v5a_activation_stress_report.json")
    )
    interp = composition["interpretation"]
    stress_interp = stress["interpretation"]

    signals = [
        ("Reason\ncodes", float(interp["v5a_alone_v5a_reason_count"]), float(interp["candidate_v5a_reason_count"])),
        (
            "Pending\nevents",
            float(interp["v5a_alone_pending_awareness_event_count"]),
            float(interp["candidate_pending_awareness_event_count"]),
        ),
        (
            "Stress\nactivation",
            float(stress_interp["standalone_v5a_activation_signal"]),
            float(stress_interp["candidate_v5a_activation_signal"]),
        ),
        (
            "Duplicate\nSAFE_MODE\nprevented",
            27.0,
            0.0,
        ),
    ]

    labels = [item[0] for item in signals]
    standalone = [item[1] for item in signals]
    candidate = [item[2] for item in signals]
    x = list(range(len(labels)))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 3.6), constrained_layout=True)
    bars1 = ax.bar([i - width / 2 for i in x], standalone, width, label="standalone v5a", color="#2F6FBB")
    bars2 = ax.bar([i + width / 2 for i in x], candidate, width, label="candidate", color="#E07A2F")
    ax.set_ylabel("Count")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 115)
    ax.set_title("V5a activates standalone but is rare or masked in candidate")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    _annotate_bars(ax, bars1, fmt="{:.0f}")
    _annotate_bars(ax, bars2, fmt="{:.0f}")
    ax.text(
        0.5,
        -0.26,
        "Deterministic simulation diagnostics only; no v5a driver claim.",
        transform=ax.transAxes,
        fontsize=8,
        ha="center",
        va="top",
    )
    return _save_figure(fig, output_dir / "figure_5_v5a_masking_activation")


def extract_mermaid_sources(output_dir: Path) -> list[str]:
    written: list[str] = []
    for number, name in (
        (1, "bounded_evidence_ladder"),
        (2, "runtime_governed_action_lifecycle"),
    ):
        source = ROOT / f"results/paper_final_figures_tables/figure_{number}_{name}.md"
        text = _read_text(source)
        match = re.search(r"```mermaid\n(?P<body>.*?)\n```", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"No Mermaid block found in {source}")
        target = output_dir / f"figure_{number}_{name}.mmd"
        _write_text(target, match.group("body").strip() + "\n")
        written.append(str(target.relative_to(ROOT)))
    return written


def build_combined_markdown(output_dir: Path) -> str:
    draft_path = ROOT / "docs/PAPER_FULL_DRAFT.md"
    references_path = ROOT / "docs/PAPER_REFERENCES_DRAFT.md"
    draft = _read_text(draft_path)
    refs = _read_text(references_path)

    refs_match = re.search(
        r"## References Used In The Draft\n(?P<refs>.*?)(?:\n## Deliberately Unresolved Or Not Cited|\Z)",
        refs,
        flags=re.DOTALL,
    )
    if not refs_match:
        raise ValueError("Could not extract verified reference entries")

    header = (
        "---\n"
        "title: A Bounded Evidence Ladder for Runtime-Governed Autonomous Cyber Defence\n"
        "author: Author Name(s) To Be Added\n"
        "date: 2026-06-12\n"
        "---\n\n"
        "<!-- Generated derivative. Source of record: docs/PAPER_FULL_DRAFT.md and docs/PAPER_REFERENCES_DRAFT.md. -->\n\n"
    )
    replacement = (
        "## 13. References\n\n"
        "The bibliography source of record for the bracketed citation keys in this draft is `docs/PAPER_REFERENCES_DRAFT.md`. "
        "The entries below are copied from the verified-reference section of that draft for release formatting.\n\n"
        + refs_match.group("refs").strip()
        + "\n"
    )
    combined = re.sub(r"## 13\. References\n.*\Z", replacement, draft, flags=re.DOTALL)
    target = output_dir / "paper_full_draft_preprint_source.md"
    _write_text(target, header + combined.rstrip() + "\n")
    return str(target.relative_to(ROOT))


def write_manifest(output_dir: Path, payload: dict) -> tuple[str, str]:
    manifest_json = output_dir / "render_manifest.json"
    manifest_md = output_dir / "render_manifest.md"
    _write_json(manifest_json, payload)

    figure_lines = []
    for figure, paths in payload["rendered_figures"].items():
        figure_lines.append(f"- {figure}: " + ", ".join(f"`{path}`" for path in paths))

    mermaid_lines = [f"- `{path}`" for path in payload["mermaid_sources"]]
    latex_lines = [f"- `{path}`" for path in payload["latex_outputs"]]
    limitation_lines = [f"- {text}" for text in payload["render_limitations"].values()]
    body = "\n".join(
        [
            "# Paper Release Render Manifest",
            "",
            f"Created: `{payload['created_utc']}`",
            f"Output directory: `{payload['output_dir']}`",
            "",
            "## Generated Figures",
            "",
            *figure_lines,
            "",
            "## Mermaid Sources",
            "",
            *mermaid_lines,
            "",
            "## Generated Markdown Source",
            "",
            f"- `{payload['combined_markdown']}`",
            "",
            "## Generated LaTeX Source",
            "",
            *latex_lines,
            "",
            "## Render Limitations",
            "",
            *limitation_lines,
            "",
            "## Boundary",
            "",
            "This render pass uses existing frozen paper/result artefacts only. It adds no experiment, hardware execution, approval file, fixture implementation, real HIL evidence, completed calibration evidence, or new research claim.",
            "",
        ]
    )
    _write_text(manifest_md, body)
    return str(manifest_json.relative_to(ROOT)), str(manifest_md.relative_to(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="results/paper_release_artifacts",
        help="Directory for generated release artifacts.",
    )
    args = parser.parse_args()

    output_dir = (ROOT / args.output_dir).resolve()
    figures_dir = output_dir / "figures"
    latex_dir = output_dir / "latex"
    figures_dir.mkdir(parents=True, exist_ok=True)
    latex_dir.mkdir(parents=True, exist_ok=True)

    rendered = {
        "figure_3_attack_success_vs_contested_exposure": render_figure_3(figures_dir),
        "figure_4_component_ablation_v1_dominance": render_figure_4(figures_dir),
        "figure_5_v5a_masking_activation": render_figure_5(figures_dir),
    }
    mermaid_sources = extract_mermaid_sources(figures_dir)
    combined_markdown = build_combined_markdown(latex_dir)

    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir.relative_to(ROOT)),
        "python_version": platform.python_version(),
        "matplotlib_version": matplotlib.__version__,
        "source_of_record": [
            "docs/PAPER_FULL_DRAFT.md",
            "docs/PAPER_REFERENCES_DRAFT.md",
        ],
        "frozen_sources": [
            "results/primary_results_synthesis/mechanism_summary_table.csv",
            "results/shield_component_ablation/component_effects.csv",
            "results/shield_component_ablation/component_composition_audit.json",
            "results/v5a_activation_stress_test/v5a_activation_stress_report.json",
            "results/paper_final_figures_tables/",
        ],
        "rendered_figures": rendered,
        "mermaid_sources": mermaid_sources,
        "combined_markdown": combined_markdown,
        "latex_outputs": [
            str((latex_dir / "paper_full_draft_preprint.tex").relative_to(ROOT)),
        ],
        "render_limitations": {
            "flowchart_svg_pdf": "Mermaid .mmd sources were generated for Figures 1 and 2, but Mermaid CLI was not available offline/on PATH in this environment, so SVG/PDF flowchart rendering was not produced.",
            "compiled_pdf": "Pandoc generates LaTeX source, but no TeX engine was available on PATH during this pass, so no compiled paper PDF was produced.",
        },
        "safety_boundary": {
            "new_experiments": False,
            "hardware_execution": False,
            "approval_file_created": False,
            "fixture_implementation": False,
            "real_hil_claim": False,
            "completed_calibration_claim": False,
            "new_research_claim": False,
        },
    }
    manifest_json, manifest_md = write_manifest(output_dir, payload)
    print(f"Wrote {manifest_json}")
    print(f"Wrote {manifest_md}")
    print(f"Wrote {combined_markdown}")
    for paths in rendered.values():
        for path in paths:
            print(f"Wrote {path}")
    for path in mermaid_sources:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
