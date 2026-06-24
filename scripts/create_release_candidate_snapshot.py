"""Create a clean local release-candidate snapshot.

This script copies the frozen paper/preprint workspace state into a dated
snapshot directory outside the active workspace. It preserves the paper-facing
artefacts, source, configs, tests, and release-relevant evidence outputs while
excluding caches, bytecode, virtual environments, and local tool junk. It does
not run experiments or hardware-facing commands.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PROJECT_PARENT = ROOT.parent

TOP_LEVEL_DIRS = [
    "configs",
    "docs",
    "Pico",
    "rgacd",
    "scripts",
    "src",
    "tests",
]

TOP_LEVEL_FILES = [
    ".gitignore",
    "CHANGED.md",
    "PROGRESS.md",
    "Projectcontext.md",
    "pyproject.toml",
    "README.md",
    "SESSION.md",
]

RESULT_DIRS = [
    "digital_twin_calibration_scaffold",
    "hil_approval_check",
    "hil_dry_run",
    "hil_readiness_gate",
    "lifecycle_timing",
    "lifecycle_timing_comparison",
    "paper_final_figures_tables",
    "paper_primary_results_package",
    "paper_release_artifacts",
    "parametric_vs_algorithmic_shield_sensitivity_10seed",
    "pi_dummy_process_wall_clock_design",
    "pi_dummy_process_wall_clock_preflight",
    "pi_lifecycle_timing",
    "pi_local_parity_readiness",
    "pi_local_parity_suite",
    "ppo_policy_evaluation",
    "primary_results_synthesis",
    "publishable_mvp_evidence_pack",
    "release_candidate_snapshot",
    "shield_component_ablation",
    "v5a_activation_stress_test",
]

EXCLUDED_DIR_NAMES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "env",
    "node_modules",
    "pytest_tmp",
    "test_run_outputs",
    "venv",
}

EXCLUDED_FILE_NAMES = {
    ".DS_Store",
    "Desktop.ini",
    "Thumbs.db",
}

EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
}

EXCLUDED_PATTERNS_FOR_MANIFEST = [
    ".git/",
    ".pytest_cache/",
    "__pycache__/",
    ".mypy_cache/",
    ".ruff_cache/",
    "pytest_tmp/",
    "pytest-cache-files-*/",
    "test_run_outputs/",
    ".venv/",
    "venv/",
    "env/",
    "node_modules/",
    "*.pyc",
    "*.pyo",
    "Thumbs.db",
    "Desktop.ini",
    "large historical result directories not required for the frozen paper/preprint release package",
]

REQUIRED_ABSENT = [
    "docs/HIL_REAL_ACTUATION_APPROVAL.md",
    "docs/PI_DUMMY_PROCESS_WALL_CLOCK_APPROVAL.md",
]

PAPER_DRAFT_PATH = "docs/PAPER_FULL_DRAFT.md"
REFERENCES_PATH = "docs/PAPER_REFERENCES_DRAFT.md"
FIGURE_TABLE_PATH = "results/paper_final_figures_tables/"
RENDER_ARTIFACT_PATH = "results/paper_release_artifacts/"
EVIDENCE_PACK_PATH = "results/publishable_mvp_evidence_pack/"
SLIM_PACKAGE_PREFIX = "runtime_governed_acd_PAPER_REVIEW_PACKAGE_"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _copy_ignore(_directory: str, names: list[str]) -> set[str]:
    ignored: set[str] = set()
    for name in names:
        if name in EXCLUDED_DIR_NAMES or name in EXCLUDED_FILE_NAMES:
            ignored.add(name)
        elif name.startswith("pytest-cache-files-"):
            ignored.add(name)
        elif Path(name).suffix in EXCLUDED_SUFFIXES:
            ignored.add(name)
    return ignored


def _copy_file(relative: str, snapshot_root: Path) -> str | None:
    source = ROOT / relative
    if not source.exists():
        return None
    target = snapshot_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    return relative


def _copy_dir(relative: str, snapshot_root: Path) -> str | None:
    source = ROOT / relative
    if not source.exists():
        return None
    target = snapshot_root / relative
    shutil.copytree(source, target, ignore=_copy_ignore)
    return relative


def _snapshot_size_bytes(snapshot_root: Path) -> int:
    return sum(path.stat().st_size for path in snapshot_root.rglob("*") if path.is_file())


def _file_count(snapshot_root: Path) -> int:
    return sum(1 for path in snapshot_root.rglob("*") if path.is_file())


def _format_size(size_bytes: int) -> str:
    value = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.3f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{size_bytes} B"


def _latest_slim_package() -> str | None:
    candidates = sorted(
        PROJECT_PARENT.glob(f"{SLIM_PACKAGE_PREFIX}*"),
        key=lambda path: path.name,
    )
    return str(candidates[-1]) if candidates else None


def _validate_absent(root: Path) -> list[str]:
    violations: list[str] = []
    for relative in REQUIRED_ABSENT:
        if (root / relative).exists():
            violations.append(relative)
    return violations


def _validate_exclusions(root: Path) -> list[str]:
    violations: list[str] = []
    for path in root.rglob("*"):
        if path.is_dir() and path.name in EXCLUDED_DIR_NAMES:
            violations.append(str(path.relative_to(root)).replace("\\", "/"))
        elif path.is_file() and (path.name in EXCLUDED_FILE_NAMES or path.suffix in EXCLUDED_SUFFIXES):
            violations.append(str(path.relative_to(root)).replace("\\", "/"))
    return violations


def _real_actuation_truth_markers(evidence_pack: dict[str, Any]) -> int | None:
    scan_summary = evidence_pack.get("scan_summary", {})
    if isinstance(scan_summary, dict) and "real_actuation_truth_count" in scan_summary:
        return int(scan_summary["real_actuation_truth_count"])
    if "real_actuation_truth_markers" in evidence_pack:
        return int(evidence_pack["real_actuation_truth_markers"])
    truth_markers = evidence_pack.get("truth_markers", {})
    if isinstance(truth_markers, dict) and "real_actuation_truth_count" in truth_markers:
        return int(truth_markers["real_actuation_truth_count"])
    return None


def _build_manifest(
    snapshot_root: Path,
    created_at: str,
    size_bytes: int,
    file_count: int,
    test_count: int,
    release_integrity_test_count: int,
    slim_package_path: str | None,
) -> dict[str, Any]:
    approval = _read_json(ROOT / "results/hil_approval_check/hil_approval_report.json")
    readiness = _read_json(ROOT / "results/hil_readiness_gate/hil_readiness_report.json")
    evidence_pack = _read_json(ROOT / "results/publishable_mvp_evidence_pack/publishable_mvp_evidence_pack.json")
    preflight = _read_json(
        ROOT / "results/pi_dummy_process_wall_clock_preflight/pi_dummy_process_wall_clock_preflight_report.json"
    )

    return {
        "snapshot_path": str(snapshot_root),
        "creation_timestamp": created_at,
        "source_workspace": str(ROOT),
        "snapshot_size_bytes": size_bytes,
        "snapshot_size_human": _format_size(size_bytes),
        "snapshot_file_count": file_count,
        "included_top_level_folders": TOP_LEVEL_DIRS + ["results (selected release-relevant subdirectories)"],
        "included_results_subdirectories": RESULT_DIRS,
        "excluded_folders_patterns": EXCLUDED_PATTERNS_FOR_MANIFEST,
        "paper_draft_path": PAPER_DRAFT_PATH,
        "references_path": REFERENCES_PATH,
        "future_session_handoff_path": "docs/FUTURE_SESSION_HANDOFF.md",
        "release_readiness_checklist_path": "docs/PAPER_RELEASE_READINESS_CHECKLIST.md",
        "data_code_availability_path": "docs/DATA_AND_CODE_AVAILABILITY_DRAFT.md",
        "reproducibility_commands_path": "docs/REPRODUCIBILITY_COMMANDS.md",
        "artifact_index_path": "docs/ARTIFACT_INDEX.md",
        "final_figure_table_path": FIGURE_TABLE_PATH,
        "rendered_release_artifact_path": RENDER_ARTIFACT_PATH,
        "evidence_pack_path": EVIDENCE_PACK_PATH,
        "slim_review_package_path": slim_package_path,
        "test_count": test_count,
        "release_integrity_test_count": release_integrity_test_count,
        "approval_status": approval.get("approval_status"),
        "approval_valid": approval.get("valid"),
        "approval_file_exists": approval.get("approval_file_exists"),
        "readiness_status": readiness.get("verdict"),
        "readiness_failures": readiness.get("failure_count"),
        "readiness_warnings": readiness.get("warning_count"),
        "real_actuation_truth_markers": _real_actuation_truth_markers(evidence_pack),
        "pi_dummy_process_preflight_verdict": preflight.get("verdict"),
        "pi_dummy_process_preflight_executable": preflight.get("executable"),
        "python_version_used": f"Python {platform.python_version()}",
        "safety_boundary": {
            "no_pi": True,
            "no_ssh_scp": True,
            "no_hardware_execution": True,
            "no_real_hil": True,
            "no_new_experiments": True,
            "no_approval_file": True,
            "no_fixture_implementation": True,
            "no_ppo_retraining": True,
            "no_maxrl_jetson_implementation": True,
            "no_quorum": True,
            "no_forbidden_hardware_or_system_actuation": True,
            "no_shield_reward_simulator_action_space_changes": True,
            "no_new_claims": True,
            "no_completed_digital_twin_calibration_claim": True,
        },
    }


def _manifest_markdown(manifest: dict[str, Any]) -> str:
    result_dirs = "\n".join(f"- `results/{name}/`" for name in manifest["included_results_subdirectories"])
    top_level = "\n".join(f"- `{name}/`" for name in manifest["included_top_level_folders"])
    exclusions = "\n".join(f"- `{pattern}`" for pattern in manifest["excluded_folders_patterns"])
    return f"""# Release Candidate Snapshot Manifest

Status: clean local preservation snapshot for the frozen paper/preprint MVP.

## Snapshot

- Snapshot path: `{manifest["snapshot_path"]}`
- Creation timestamp: `{manifest["creation_timestamp"]}`
- Source workspace: `{manifest["source_workspace"]}`
- Snapshot size: `{manifest["snapshot_size_human"]}`
- Snapshot file count: `{manifest["snapshot_file_count"]}`
- Slim review package recorded: `{manifest["slim_review_package_path"]}`

## Included Top-Level Content

{top_level}

## Included Result Directories

{result_dirs}

## Exclusions

{exclusions}

## Paper Artefacts

- Paper draft: `{manifest["paper_draft_path"]}`
- References: `{manifest["references_path"]}`
- Final figure/table specs: `{manifest["final_figure_table_path"]}`
- Rendered release artifacts: `{manifest["rendered_release_artifact_path"]}`
- Evidence pack: `{manifest["evidence_pack_path"]}`

## Verification State Recorded

- Python version used for snapshot script: `{manifest["python_version_used"]}`
- Full pytest count: `{manifest["test_count"]}`
- Release-integrity test count: `{manifest["release_integrity_test_count"]}`
- Approval status: `{manifest["approval_status"]}`
- Approval valid: `{manifest["approval_valid"]}`
- Approval file exists: `{manifest["approval_file_exists"]}`
- HIL readiness status: `{manifest["readiness_status"]}`
- HIL readiness failures: `{manifest["readiness_failures"]}`
- HIL readiness warnings: `{manifest["readiness_warnings"]}`
- Real-actuation truth markers: `{manifest["real_actuation_truth_markers"]}`
- Pi dummy-process preflight verdict: `{manifest["pi_dummy_process_preflight_verdict"]}`
- Pi dummy-process fixture executable: `{manifest["pi_dummy_process_preflight_executable"]}`

## Safety Boundary

This snapshot adds no evidence, no Pi access, no SSH/SCP, no hardware execution,
no approval file, no real HIL, no new experiments, no fixture implementation,
no PPO retraining, no MaxRL/Jetson implementation, no quorum, no
forbidden hardware/system actuation, and no
shield/reward/simulator/action-space changes. It adds no new research claims
and does not claim completed digital-twin calibration.
"""


def _release_doc_markdown(manifest: dict[str, Any]) -> str:
    result_dirs = "\n".join(f"- `results/{name}/`" for name in manifest["included_results_subdirectories"])
    exclusions = "\n".join(f"- `{pattern}`" for pattern in manifest["excluded_folders_patterns"])
    return f"""# Release Candidate Snapshot

Status: clean local release snapshot for the frozen paper/preprint MVP.

## Snapshot

- Snapshot path: `{manifest["snapshot_path"]}`
- Creation timestamp: `{manifest["creation_timestamp"]}`
- Source workspace: `{manifest["source_workspace"]}`
- Snapshot size: `{manifest["snapshot_size_human"]}`
- Snapshot file count: `{manifest["snapshot_file_count"]}`
- Purpose: preserve the current paper, rendered release artifacts, evidence package, source, configs, scripts, and tests before any future hardware branch or implementation work.

## Current Project Status

- Primary paper/preprint package is frozen and release-ready after minor human polish.
- Rendered release artifacts exist for Figures 3-5; Figure 1/2 Mermaid source remains the canonical flowchart derivative until Mermaid CLI rendering is available.
- Slim paper-review package recorded: `{manifest["slim_review_package_path"]}`.
- Pi dummy-process wall-clock fixture is planned/reviewed/preflighted but blocked before implementation.
- Approval remains `missing`.
- HIL readiness remains `{manifest["readiness_status"]}`.
- Real-actuation truth markers remain `{manifest["real_actuation_truth_markers"]}`.

## Included Top-Level Content

- `configs/`
- `docs/`
- `Pico/`
- selected release-relevant `results/` subdirectories listed below
- `rgacd/`
- `scripts/`
- `src/`
- `tests/`
- top-level project files such as `README.md`, `pyproject.toml`, `PROGRESS.md`, `SESSION.md`, and `CHANGED.md`

## Preserved Paper Artefacts

- `docs/PAPER_FULL_DRAFT.md`
- `docs/PAPER_REFERENCES_DRAFT.md`
- `docs/FUTURE_SESSION_HANDOFF.md`
- `docs/PAPER_RELEASE_READINESS_CHECKLIST.md`
- `docs/DATA_AND_CODE_AVAILABILITY_DRAFT.md`
- `docs/REPRODUCIBILITY_COMMANDS.md`
- `docs/ARTIFACT_INDEX.md`
- `results/paper_final_figures_tables/`
- `results/paper_release_artifacts/`
- `results/paper_primary_results_package/`
- `results/publishable_mvp_evidence_pack/`

## Preserved Research/Evidence Artefacts

{result_dirs}
- `configs/`
- `src/`
- `scripts/`
- `tests/`

## Exclusions

The snapshot copy excludes local development and cache artefacts:

{exclusions}

## Verification Snapshot

- Python version used for snapshot script: `{manifest["python_version_used"]}`
- Full pytest count: `{manifest["test_count"]}`
- Release-integrity test count: `{manifest["release_integrity_test_count"]}`
- Approval status: `{manifest["approval_status"]}`
- Approval valid: `{manifest["approval_valid"]}`
- Approval file exists: `{manifest["approval_file_exists"]}`
- Readiness status: `{manifest["readiness_status"]}`
- HIL readiness failures: `{manifest["readiness_failures"]}`
- HIL readiness warnings: `{manifest["readiness_warnings"]}`
- Real-actuation truth markers: `{manifest["real_actuation_truth_markers"]}`
- Pi dummy-process preflight verdict: `{manifest["pi_dummy_process_preflight_verdict"]}`
- Pi dummy-process fixture executable: `{manifest["pi_dummy_process_preflight_executable"]}`

## Safety Boundary

This snapshot adds no evidence, no Pi access, no SSH/SCP, no hardware execution,
no approval file, no real HIL, no new experiments, no fixture implementation,
no PPO retraining, no MaxRL/Jetson implementation, no quorum, no
forbidden hardware/system actuation, and no
shield/reward/simulator/action-space changes. It adds no new research claims
and does not claim completed digital-twin calibration.

## Manifest Files

- Markdown manifest: `results/release_candidate_snapshot/snapshot_manifest.md`
- JSON manifest: `results/release_candidate_snapshot/snapshot_manifest.json`
"""


def create_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    created_at = datetime.now().astimezone().isoformat(timespec="seconds")
    if args.output_dir:
        snapshot_root = Path(args.output_dir).resolve()
    else:
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        snapshot_root = PROJECT_PARENT / f"runtime_governed_acd_RELEASE_CANDIDATE_SNAPSHOT_{stamp}"

    if snapshot_root.exists():
        raise FileExistsError(f"Snapshot path already exists: {snapshot_root}")
    if ROOT in snapshot_root.parents or snapshot_root == ROOT:
        raise ValueError("Snapshot path must be outside the active workspace.")

    active_violations = _validate_absent(ROOT)
    if active_violations:
        raise RuntimeError(f"Approval files unexpectedly exist in active workspace: {active_violations}")

    snapshot_root.mkdir(parents=True)

    included: list[str] = []
    missing: list[str] = []
    for relative in TOP_LEVEL_DIRS:
        copied = _copy_dir(relative, snapshot_root)
        if copied is None:
            missing.append(relative)
        else:
            included.append(relative)

    for relative in TOP_LEVEL_FILES:
        copied = _copy_file(relative, snapshot_root)
        if copied is None:
            missing.append(relative)
        else:
            included.append(relative)

    results_root = snapshot_root / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    for name in RESULT_DIRS:
        relative = f"results/{name}"
        copied = _copy_dir(relative, snapshot_root)
        if copied is None:
            missing.append(relative)
        else:
            included.append(relative)

    snapshot_violations = _validate_absent(snapshot_root) + _validate_exclusions(snapshot_root)
    if snapshot_violations:
        raise RuntimeError(f"Forbidden snapshot contents: {snapshot_violations[:20]}")

    slim_package_path = args.slim_review_package or _latest_slim_package()
    size_bytes = _snapshot_size_bytes(snapshot_root)
    file_count = _file_count(snapshot_root)
    manifest = _build_manifest(
        snapshot_root=snapshot_root,
        created_at=created_at,
        size_bytes=size_bytes,
        file_count=file_count,
        test_count=args.test_count,
        release_integrity_test_count=args.release_integrity_test_count,
        slim_package_path=slim_package_path,
    )
    manifest["included_paths"] = included
    manifest["missing_optional_paths"] = missing

    release_doc = _release_doc_markdown(manifest)
    manifest_md = _manifest_markdown(manifest)
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True)

    active_release_doc = ROOT / "docs/RELEASE_CANDIDATE_SNAPSHOT.md"
    active_manifest_md = ROOT / "results/release_candidate_snapshot/snapshot_manifest.md"
    active_manifest_json = ROOT / "results/release_candidate_snapshot/snapshot_manifest.json"

    _write_text(active_release_doc, release_doc)
    _write_text(active_manifest_md, manifest_md)
    _write_text(active_manifest_json, manifest_json + "\n")

    _write_text(snapshot_root / "docs/RELEASE_CANDIDATE_SNAPSHOT.md", release_doc)
    _write_text(snapshot_root / "results/release_candidate_snapshot/snapshot_manifest.md", manifest_md)
    _write_text(snapshot_root / "results/release_candidate_snapshot/snapshot_manifest.json", manifest_json + "\n")

    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", help="Snapshot directory to create. Defaults to a timestamped sibling.")
    parser.add_argument("--test-count", type=int, default=420)
    parser.add_argument("--release-integrity-test-count", type=int, default=19)
    parser.add_argument("--slim-review-package", help="Path to the slim paper-review package to record.")
    return parser.parse_args()


def main() -> None:
    manifest = create_snapshot(parse_args())
    print(json.dumps({
        "snapshot_path": manifest["snapshot_path"],
        "snapshot_size_human": manifest["snapshot_size_human"],
        "snapshot_file_count": manifest["snapshot_file_count"],
        "approval_status": manifest["approval_status"],
        "readiness_status": manifest["readiness_status"],
        "real_actuation_truth_markers": manifest["real_actuation_truth_markers"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
