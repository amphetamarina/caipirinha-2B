"""Lazy-materializing deterministic Linux Shadow VFS and verifier for ShadowShell."""

from .shell import RunResult, ShadowShell
from .verifier import LazyConsistencyTracker, RewardBreakdown, verify_output, validate_prompt_structure
from .vfs import Inode, SessionConfig, ShadowVFS

__all__ = [
    "Inode",
    "LazyConsistencyTracker",
    "RewardBreakdown",
    "RunResult",
    "SessionConfig",
    "ShadowShell",
    "ShadowVFS",
    "validate_prompt_structure",
    "verify_output",
]
