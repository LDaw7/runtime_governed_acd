"""Runtime-governed autonomous cyber-defence research framework.

This package implements a local-only simulator and evaluation harness for
studying runtime safety shields around autonomous cyber-defence action
selection. It is not a production IDS and it does not perform public-network
scanning, exploitation, credential access, persistence, or malware deployment.
"""

from rgacd.envs.actions import ActionName, ActionSpec, get_action_spec
from rgacd.envs.state import DefenceState

__all__ = [
    "ActionName",
    "ActionSpec",
    "DefenceState",
    "get_action_spec",
]

