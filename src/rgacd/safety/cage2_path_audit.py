"""Static safety and provenance checks for the future CAGE-2 adapter branch."""

from __future__ import annotations

import ast
from pathlib import Path

from rgacd.analysis.cage2_debugged_preflight import source_tree_sha256


ADAPTER_MODULES = (
    Path("src/rgacd/cage2/adapter.py"),
    Path("src/rgacd/cage2/governor.py"),
)
FORBIDDEN_DECISION_ATTRIBUTES = frozenset({"get_true_state", "get_reward_breakdown"})


def audit_adapter_authority(project_root: str | Path = ".") -> list[str]:
    """Return authority/import violations for the reviewed adapter modules."""

    root = Path(project_root)
    issues: list[str] = []
    for relative in ADAPTER_MODULES:
        path = root / relative
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(name.name == "CybORG" or name.name.startswith("CybORG.") for name in node.names):
                    issues.append(f"{relative}: direct CybORG import")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "CybORG" or module.startswith("CybORG."):
                    issues.append(f"{relative}: direct CybORG import")
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_DECISION_ATTRIBUTES:
                issues.append(f"{relative}: forbidden decision-time attribute {node.attr}")
    return issues


def audit_pinned_monitor_remove_path(source_root: str | Path, expected_hash: str) -> list[str]:
    """Check the reviewed native Monitor-to-Remove relationship without importing it."""

    root = Path(source_root)
    issues: list[str] = []
    if source_tree_sha256(root) != expected_hash:
        return ["Debugged_CybORG source-tree fingerprint mismatch"]
    monitor = root / "CybORG/Shared/Actions/AbstractActions/Monitor.py"
    remove = root / "CybORG/Shared/Actions/AbstractActions/Remove.py"
    if "add_sus_pids" not in monitor.read_text(encoding="utf-8"):
        issues.append("Monitor no longer records suspicious PIDs")
    if "parent_session.sus_pids" not in remove.read_text(encoding="utf-8"):
        issues.append("Remove no longer reads the reviewed native suspicious-PID path")
    return issues
