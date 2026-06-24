"""Optional Jetson edge-inference target placeholder."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class JetsonInferenceStub:
    """Records intended edge inference deployment without requiring hardware."""

    model_name: str = "not_configured"
    dry_run: bool = True

    def describe(self) -> dict[str, str | bool]:
        return {
            "target": "jetson_orin_nano_class",
            "model_name": self.model_name,
            "dry_run": self.dry_run,
            "status": "stub_only",
        }

