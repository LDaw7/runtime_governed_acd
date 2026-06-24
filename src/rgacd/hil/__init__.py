"""Dry-run HIL instrumentation.

This package intentionally contains no real hardware execution path.
"""

from rgacd.hil.command_schema import HILCommand, HILCommandResult
from rgacd.hil.dry_run_controller import DryRunHILController

__all__ = ["DryRunHILController", "HILCommand", "HILCommandResult"]
