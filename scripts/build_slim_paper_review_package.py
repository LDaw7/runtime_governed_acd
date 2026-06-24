"""Build a slim paper/preprint review package from the live workspace.

The package is for internal review and workshop/preprint preparation. It is
not a full repository archive. It copies paper-facing documents, rendered
release artifacts, and compact evidence summaries only. It deliberately omits
raw logs, caches, virtual environments, approval files, and bulky historical
results.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT_PARENT = ROOT.parent


DOC_FILES = [
    "docs/PAPER_FULL_DRAFT.md",
    "docs/PAPER_REFERENCES_DRAFT.md",
    "docs/PAPER_RELEASE_READINESS_CHECKLIST.md",
    "docs/DATA_AND_CODE_AVAILABILITY_DRAFT.md",
    "docs/REPRODUCIBILITY_COMMANDS.md",
    "docs/ARTIFACT_INDEX.md",
    "docs/FUTURE_SESSION_HANDOFF.md",
    "docs/RELEASE_CANDIDATE_SNAPSHOT.md",
    "docs/PAPER_FINAL_PACKAGE_AUDIT.md",
    "docs/PAPER_HUMAN_READ_POLISH_NOTES.md",
    "docs/START_HERE_FOR_AGENTS.md",
]

FULL_DIRS = [
    "results/paper_final_figures_tables",
    "results/paper_release_artifacts",
    "results/paper_primary_results_package",
    "results/primary_results_synthesis",
]

SELECTED_FILES = [
    "results/publishable_mvp_evidence_pack/publishable_mvp_evidence_pack.md",
    "results/publishable_mvp_evidence_pack/publishable_mvp_evidence_pack.json",
    "results/publishable_mvp_evidence_pack/evidence_to_claim_matrix.csv",
    "results/publishable_mvp_evidence_pack/stage_status_table.csv",
    "results/publishable_mvp_evidence_pack/missing_evidence_table.csv",
    "results/publishable_mvp_evidence_pack/next_steps_table.csv",
    "results/publishable_mvp_evidence_pack/manifest.md",
    "results/publishable_mvp_evidence_pack/manifest.json",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/key_findings_table.csv",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/claim_boundary_table.csv",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/common_mode_limits.csv",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/mechanism_claim_boundary.csv",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/mechanism_audit.json",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/mechanism_audit_report.md",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/sensitivity_interpretation.json",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/sensitivity_interpretation_report.md",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/pilot_vs_10seed_confirmation_report.md",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/pilot_vs_10seed_confirmation_report.json",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/manifest.md",
    "results/parametric_vs_algorithmic_shield_sensitivity_10seed/manifest.json",
    "results/shield_component_ablation/component_ablation_report.md",
    "results/shield_component_ablation/component_ablation_report.json",
    "results/shield_component_ablation/component_composition_audit.md",
    "results/shield_component_ablation/component_composition_audit.json",
    "results/shield_component_ablation/component_effects.csv",
    "results/shield_component_ablation/component_claim_boundary.csv",
    "results/shield_component_ablation/candidate_vs_v1_diagnostics.csv",
    "results/shield_component_ablation/reason_code_activation_by_shield.csv",
    "results/shield_component_ablation/manifest.md",
    "results/shield_component_ablation/manifest.json",
    "results/v5a_activation_stress_test/v5a_activation_stress_report.md",
    "results/v5a_activation_stress_test/v5a_activation_stress_report.json",
    "results/v5a_activation_stress_test/v5a_claim_boundary.csv",
    "results/v5a_activation_stress_test/v5a_reason_code_activation.csv",
    "results/v5a_activation_stress_test/candidate_vs_v1_under_lifecycle_stress.csv",
    "results/v5a_activation_stress_test/manifest.md",
    "results/v5a_activation_stress_test/manifest.json",
    "results/hil_approval_check/hil_approval_report.md",
    "results/hil_approval_check/hil_approval_report.json",
    "results/hil_readiness_gate/hil_readiness_report.md",
    "results/hil_readiness_gate/hil_readiness_report.json",
    "results/pi_dummy_process_wall_clock_preflight/pi_dummy_process_wall_clock_preflight_report.md",
    "results/pi_dummy_process_wall_clock_preflight/pi_dummy_process_wall_clock_preflight_report.json",
    "scripts/render_paper_release_artifacts.py",
]

EXCLUDED_PATTERNS = [
    ".git/",
    ".pytest_cache/",
    "__pycache__/",
    ".mypy_cache/",
    ".ruff_cache/",
    "node_modules/",
    ".venv/",
    "venv/",
    "env/",
    "*.pyc",
    "*.pyo",
    "logs/",
    "raw historical results",
    "full HIL dry-run logs",
    "approval files",
    "old review packages",
]

REQUIRED_ABSENT = [
    "docs/HIL_REAL_ACTUATION_APPROVAL.md",
    "docs/PI_DUMMY_PROCESS_WALL_CLOCK_APPROVAL.md",
]


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_file(relative: str, package_root: Path) -> str:
    source = ROOT / relative
    if not source.exists():
        raise FileNotFoundError(relative)
    target = package_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return relative


def _copy_dir(relative: str, package_root: Path) -> list[str]:
    source = ROOT / relative
    if not source.exists():
        raise FileNotFoundError(relative)
    target = package_root / relative
    if target.exists():
        shutil.rmtree(target)
    ignore = shutil.ignore_patterns(
        "__pycache__",
        ".pytest_cache",
        "*.pyc",
        "*.pyo",
        "logs",
        ".git",
        "node_modules",
    )
    shutil.copytree(source, target, ignore=ignore)
    return [str(path.relative_to(package_root)).replace("\\", "/") for path in target.rglob("*") if path.is_file()]


def _package_size_bytes(package_root: Path) -> int:
    return sum(path.stat().st_size for path in package_root.rglob("*") if path.is_file())


def _file_count(package_root: Path) -> int:
    return sum(1 for path in package_root.rglob("*") if path.is_file())


def _format_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.3f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size_bytes} B"


def _validate_no_forbidden(package_root: Path) -> list[str]:
    violations: list[str] = []
    for relative in REQUIRED_ABSENT:
        if (package_root / relative).exists():
            violations.append(relative)
    for path in package_root.rglob("*"):
        if path.is_dir() and path.name in {".git", "__pycache__", ".pytest_cache", "node_modules"}:
            violations.append(str(path.relative_to(package_root)))
        if path.is_file() and path.suffix in {".pyc", ".pyo"}:
            violations.append(str(path.relative_to(package_root)))
    return violations


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_package(package_root: Path) -> dict:
    if package_root.exists():
        raise FileExistsError(f"Package root already exists: {package_root}")
    package_root.mkdir(parents=True)

    included_files: list[str] = []
    included_dirs: list[str] = []
    for relative in DOC_FILES:
        included_files.append(_copy_file(relative, package_root))
    for relative in FULL_DIRS:
        copied = _copy_dir(relative, package_root)
        included_dirs.append(relative)
        included_files.extend(copied)
    for relative in SELECTED_FILES:
        included_files.append(_copy_file(relative, package_root))

    approval = _read_json(ROOT / "results/hil_approval_check/hil_approval_report.json")
    readiness = _read_json(ROOT / "results/hil_readiness_gate/hil_readiness_report.json")
    evidence_pack = _read_json(ROOT / "results/publishable_mvp_evidence_pack/publishable_mvp_evidence_pack.json")
    preflight = _read_json(
        ROOT / "results/pi_dummy_process_wall_clock_preflight/pi_dummy_process_wall_clock_preflight_report.json"
    )

    created = datetime.now().astimezone().isoformat(timespec="seconds")
    size_bytes = _package_size_bytes(package_root)
    violations = _validate_no_forbidden(package_root)
    if violations:
        raise RuntimeError(f"Forbidden package contents: {violations}")

    real_actuation_truth_markers = evidence_pack.get("real_actuation_truth_markers")
    if real_actuation_truth_markers is None:
        real_actuation_truth_markers = evidence_pack.get("truth_markers", {}).get("real_actuation_truth_count")
    if real_actuation_truth_markers is None:
        real_actuation_truth_markers = evidence_pack.get("scan_summary", {}).get("real_actuation_truth_count")

    manifest = {
        "package_path": str(package_root),
        "created": created,
        "source_workspace": str(ROOT),
        "purpose": "Slim paper/preprint review package for internal review and workshop/preprint preparation.",
        "package_size_bytes": size_bytes,
        "package_size_human": _format_size(size_bytes),
        "file_count": _file_count(package_root),
        "included_directories": included_dirs,
        "included_files": sorted(set(included_files)),
        "excluded_patterns": EXCLUDED_PATTERNS,
        "full_archive_note": "This is not the full repository archive. The preservation snapshot exists separately.",
        "approval_status": approval.get("approval_status") or approval.get("status"),
        "approval_valid": approval.get("approval_valid", approval.get("valid")),
        "real_actuation_approved": approval.get("real_actuation_approved", approval.get("real_actuation_allowed")),
        "readiness_verdict": readiness.get("verdict"),
        "readiness_failures": readiness.get("failure_count"),
        "readiness_warnings": readiness.get("warning_count"),
        "real_actuation_truth_markers": real_actuation_truth_markers,
        "preflight_verdict": preflight.get("verdict"),
        "preflight_executable": preflight.get("executable"),
        "python_version": platform.python_version(),
        "safety_boundary": {
            "real_hil_claim": False,
            "completed_calibration_claim": False,
            "pico_quorum_claim": False,
            "production_ot_claim": False,
            "universal_candidate_superiority_claim": False,
            "approval_file_included": False,
            "raw_logs_included": False,
            "new_experiments": False,
            "fixture_implementation": False,
        },
    }

    readme = f"""# Runtime-Governed ACD Paper Review Package

Status: slim paper/preprint review package generated from the live workspace.

This package is for internal review and workshop/preprint preparation. It is not
the full repository archive and does not replace the preservation snapshot.

## Contents

- Paper draft, references, release checklist, availability wording, reproducibility notes, and artifact index.
- Final table/figure specifications.
- Release-rendered chart assets for Figures 3-5 and Mermaid sources for Figures 1-2.
- Generated preprint Markdown and LaTeX source.
- Paper primary-results package and compact evidence summaries.
- Compact approval/readiness/preflight reports that preserve the release boundary.

## Boundary

No real HIL, completed calibration, Pico quorum control, production/OT deployment,
MaxRL/Jetson implementation, universal candidate-superiority claim, formal safety
proof, approval file, hardware execution, or new experiment is included here.

## Package Metadata

- Created: `{created}`
- Source workspace: `{ROOT}`
- Package size: `{_format_size(size_bytes)}`
- File count: `{_file_count(package_root)}`
- Approval status: `{manifest["approval_status"]}`
- HIL readiness: `{manifest["readiness_verdict"]}`
- Real-actuation truth markers: `{manifest["real_actuation_truth_markers"]}`

The full machine-readable inventory is in `PACKAGE_MANIFEST.json`.
"""
    _write_text(package_root / "PACKAGE_README.md", readme)

    manifest["package_size_bytes"] = _package_size_bytes(package_root)
    manifest["package_size_human"] = _format_size(manifest["package_size_bytes"])
    manifest["file_count"] = _file_count(package_root) + 2

    def manifest_markdown() -> str:
        return "\n".join(
            [
                "# Package Manifest",
                "",
                f"- Package path: `{manifest['package_path']}`",
                f"- Created: `{manifest['created']}`",
                f"- Source workspace: `{manifest['source_workspace']}`",
                f"- Package size: `{manifest['package_size_human']}`",
                f"- File count: `{manifest['file_count']}`",
                f"- Approval status: `{manifest['approval_status']}`",
                f"- Approval valid: `{manifest['approval_valid']}`",
                f"- HIL readiness: `{manifest['readiness_verdict']}`",
                f"- Readiness failures: `{manifest['readiness_failures']}`",
                f"- Readiness warnings: `{manifest['readiness_warnings']}`",
                f"- Real-actuation truth markers: `{manifest['real_actuation_truth_markers']}`",
                f"- Pi dummy-process preflight verdict: `{manifest['preflight_verdict']}`",
                f"- Pi dummy-process fixture executable: `{manifest['preflight_executable']}`",
                "",
                "## Included Directories",
                "",
                *[f"- `{item}`" for item in manifest["included_directories"]],
                "",
                "## Excluded Patterns",
                "",
                *[f"- `{item}`" for item in EXCLUDED_PATTERNS],
                "",
                "## Safety Boundary",
                "",
                "This package is paper-facing only. It includes no approval file, raw logs, hardware execution, fixture implementation, new experiment, real-HIL claim, completed-calibration claim, Pico quorum-control claim, production/OT claim, universal candidate-superiority claim, or formal safety-proof claim.",
                "",
            ]
        )

    _write_text(package_root / "PACKAGE_MANIFEST.md", manifest_markdown())
    _write_text(package_root / "PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    manifest["package_size_bytes"] = _package_size_bytes(package_root)
    manifest["package_size_human"] = _format_size(manifest["package_size_bytes"])
    manifest["file_count"] = _file_count(package_root)
    _write_text(package_root / "PACKAGE_MANIFEST.md", manifest_markdown())
    _write_text(package_root / "PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=None, help="Package directory to create.")
    args = parser.parse_args()
    if args.output_dir:
        package_root = Path(args.output_dir).resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        package_root = PROJECT_PARENT / f"runtime_governed_acd_PAPER_REVIEW_PACKAGE_{stamp}"
    manifest = build_package(package_root)
    print(f"Package path: {manifest['package_path']}")
    print(f"Package size: {manifest['package_size_human']}")
    print(f"File count: {manifest['file_count']}")
    print("Manifest: PACKAGE_MANIFEST.md")
    print("Manifest: PACKAGE_MANIFEST.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
