"""
Ground Truth Evaluation Engine for EnterpriseSim.

Provides:
- Monotonic Event Journal & Gap Detection (journal.py)
- Declarative Business Invariants Engine (invariants.py)
- Fast Reset & Deterministic Replay Engine (replay.py)
"""

from enterprisesim.evaluation.invariants import (
    InvariantChecker,
    InvariantCheckReport,
    InvariantDetectionEngine,
    InvariantRuleResult,
    InvariantSeverity,
    InvariantViolation,
    InvariantViolationError,
)
from enterprisesim.evaluation.journal import (
    JournalEventCreate,
    JournalEventResponse,
    JournalService,
    PhaseValidationResult,
    SequenceCheckResponse,
    SequenceGap,
    SequenceVerificationResult,
)
from enterprisesim.evaluation.replay import (
    DeterministicReplayEngine,
    FastResetManager,
    ReplayDiffReport,
    ReplayDivergence,
    ReplayEngine,
    ReplayReport,
    ResetMode,
)

__all__ = [
    # Journal
    "JournalService",
    "SequenceGap",
    "PhaseValidationResult",
    "SequenceVerificationResult",
    "JournalEventCreate",
    "JournalEventResponse",
    "SequenceCheckResponse",
    # Invariants
    "InvariantDetectionEngine",
    "InvariantChecker",
    "InvariantSeverity",
    "InvariantViolation",
    "InvariantRuleResult",
    "InvariantCheckReport",
    "InvariantViolationError",
    # Reset & Replay
    "FastResetManager",
    "ResetMode",
    "DeterministicReplayEngine",
    "ReplayEngine",
    "ReplayDivergence",
    "ReplayDiffReport",
    "ReplayReport",
]
