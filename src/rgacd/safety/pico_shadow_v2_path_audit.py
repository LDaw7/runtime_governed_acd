"""Static forbidden-path audit for the Pico shadow v2 observability modules.

AST-based, so it inspects *actual* constructs (imports, calls, keywords) rather
than matching words in strings or comments — the inventory module legitimately
contains the literals ``scan``/``discover`` as forbidden keys it rejects, and a
token scan would false-positive on exactly the module designed to be safe.

It confirms the no-device modules cannot reach a real execution path: no
subprocess/shell, no public-network/socket, no GPIO/hardware bus, no
``os.system``/``eval``/``exec``, and no discovery/scan symbol imported from the
serial layer.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# v2-specific modules. The trace-validator extension lives in a shared module and
# is exercised by its own tests; this audit covers the self-contained v2 surface.
PICO_SHADOW_V2_MODULES: tuple[str, ...] = (
    "src/rgacd/hil/pico_shadow_v2_inventory.py",
    "src/rgacd/hil/pico_shadow_v2_observability.py",
    "src/rgacd/analysis/pico_shadow_v2_comparator.py",
    "src/rgacd/analysis/pico_shadow_v2_observability_report.py",
    "src/rgacd/results/pico_shadow_v2_manifest.py",
)

FORBIDDEN_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "subprocess",
        "socket",
        "asyncio",
        "requests",
        "urllib",
        "http",
        "ftplib",
        "telnetlib",
        "paramiko",
        "smbus",
        "smbus2",
        "spidev",
        "serial",  # pyserial: device transport must not be imported by no-device modules
        "RPi",
        "gpiozero",
        "pigpio",
        "ctypes",
    }
)

# Call names that imply a real execution path.
FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset({"eval", "exec", "__import__", "compile"})
FORBIDDEN_OS_ATTRS: frozenset[str] = frozenset({"system", "popen", "exec", "execv", "execve", "spawn", "spawnv"})

# Symbols that, if imported from the serial layer, indicate discovery/scan.
_DISCOVERY_PREFIXES: tuple[str, ...] = ("discover", "scan", "enumerate", "list_ports", "auto")


@dataclass(slots=True)
class PathAuditViolation:
    path: str
    kind: str
    detail: str
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "kind": self.kind, "detail": self.detail, "line": self.line}


@dataclass(slots=True)
class PathAuditResult:
    scanned_files: int = 0
    missing_files: list[str] = field(default_factory=list)
    violations: list[PathAuditViolation] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.violations and not self.missing_files

    def to_dict(self) -> dict[str, Any]:
        return {
            "clean": self.clean,
            "scanned_files": self.scanned_files,
            "missing_files": list(self.missing_files),
            "violation_count": len(self.violations),
            "violations": [violation.to_dict() for violation in self.violations],
        }


def audit_pico_shadow_v2_paths(project_root: str | Path | None = None) -> PathAuditResult:
    root = Path(project_root) if project_root is not None else Path.cwd()
    result = PathAuditResult()
    for relative in PICO_SHADOW_V2_MODULES:
        path = root / relative
        if not path.is_file():
            result.missing_files.append(relative)
            continue
        result.scanned_files += 1
        result.violations.extend(audit_module_source(path, label=relative))
    return result


def audit_module_source(path: str | Path, *, label: str | None = None) -> list[PathAuditViolation]:
    source = Path(path).read_text(encoding="utf-8")
    name = label if label is not None else str(path)
    tree = ast.parse(source, filename=str(path))
    violations: list[PathAuditViolation] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_module = alias.name.split(".")[0]
                if root_module in FORBIDDEN_IMPORT_ROOTS:
                    violations.append(PathAuditViolation(name, "forbidden_import", alias.name, node.lineno))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root_module = module.split(".")[0]
            if root_module in FORBIDDEN_IMPORT_ROOTS:
                violations.append(PathAuditViolation(name, "forbidden_import", module, node.lineno))
            if module.endswith("pico_serial"):
                for alias in node.names:
                    if _looks_like_discovery(alias.name):
                        violations.append(
                            PathAuditViolation(name, "forbidden_discovery_symbol", alias.name, node.lineno)
                        )
        elif isinstance(node, ast.Call):
            violations.extend(_audit_call(node, name))

    return violations


def _audit_call(node: ast.Call, name: str) -> list[PathAuditViolation]:
    violations: list[PathAuditViolation] = []
    for keyword in node.keywords:
        if keyword.arg == "shell" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True:
            violations.append(PathAuditViolation(name, "shell_true", "shell=True", node.lineno))

    func = node.func
    if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALL_NAMES:
        violations.append(PathAuditViolation(name, "forbidden_call", func.id, node.lineno))
    elif isinstance(func, ast.Attribute):
        if isinstance(func.value, ast.Name) and func.value.id == "os" and func.attr in FORBIDDEN_OS_ATTRS:
            violations.append(PathAuditViolation(name, "forbidden_call", f"os.{func.attr}", node.lineno))
        if _looks_like_discovery(func.attr):
            violations.append(PathAuditViolation(name, "forbidden_discovery_call", func.attr, node.lineno))
    return violations


def _looks_like_discovery(symbol: str) -> bool:
    lowered = symbol.lower()
    return any(lowered.startswith(prefix) for prefix in _DISCOVERY_PREFIXES)
