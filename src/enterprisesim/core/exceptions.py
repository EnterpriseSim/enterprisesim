"""
EnterpriseSim Core Exceptions.
Standard exception hierarchy for database persistence and runtime errors.
"""


class EnterpriseSimError(Exception):
    """Base exception for all EnterpriseSim errors."""

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.message = message
        self.code = code or self.__class__.__name__

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class EnterpriseSimDatabaseError(EnterpriseSimError):
    """Base exception for database errors."""

    pass


class DatabaseConnectionError(EnterpriseSimDatabaseError):
    """Raised when connecting to PostgreSQL fails."""

    pass


class DatabaseNotFoundError(EnterpriseSimDatabaseError):
    """Raised when a requested database (or template) does not exist."""

    pass


class DatabaseInitializationError(EnterpriseSimDatabaseError):
    """Raised when schema creation or table initialization fails."""

    pass


class DatabaseSnapshotError(EnterpriseSimDatabaseError):
    """Raised when creating a template database snapshot fails."""

    pass


class DatabaseRestoreError(EnterpriseSimDatabaseError):
    """Raised when restoring from a template database fails."""

    pass


# Compatibility aliases
SnapshotError = DatabaseSnapshotError
RestoreError = DatabaseRestoreError


class InvariantViolationError(EnterpriseSimError):
    """Raised when a business invariant is violated."""

    pass


class WorkflowExecutionError(EnterpriseSimError):
    """Raised when a workflow execution step fails."""

    pass


class NotFoundError(EnterpriseSimError):
    """Raised when an entity is not found in the database (maps to HTTP 404)."""

    pass


class ValidationError(EnterpriseSimError, ValueError):
    """Raised when input parameters fail domain validation rules (maps to HTTP 422 / 400)."""

    pass


class ConflictError(EnterpriseSimError):
    """Raised when an operation conflicts with existing unique constraints or concurrent state (maps to HTTP 409)."""

    pass


class BusinessRuleViolationError(EnterpriseSimError):
    """Base class for all business invariant and domain rule violations (maps to HTTP 400)."""

    pass


class InvalidStateTransitionError(BusinessRuleViolationError):
    """Raised when an illegal status DAG jump is attempted."""

    pass


class InsufficientStockError(BusinessRuleViolationError):
    """Raised when inventory reservation or adjustment would result in negative available stock."""

    pass


class ExcessiveRefundError(BusinessRuleViolationError):
    """Raised when refund amount exceeds total paid amount on an order."""

    pass


class DuplicatePaymentError(BusinessRuleViolationError):
    """Raised when payment is submitted for an already fully paid invoice or exceeds remaining balance."""

    pass


class UnbalancedLedgerError(BusinessRuleViolationError, InvariantViolationError):
    """Raised when double-entry debits do not equal credits."""

    pass


# ------------------------------------------------------------------
# Failure Injection & Concurrency Exceptions
# ------------------------------------------------------------------


class FailureInjectionError(EnterpriseSimError):
    """Base class for all simulated failure injection exceptions."""

    pass


class LostAckError(FailureInjectionError):
    """Transaction committed in database, but acknowledgement dropped (SCEN-01)."""

    def __init__(
        self,
        message: str = "Transaction committed successfully but acknowledgement was dropped.",
        code: str = "LOST_ACK",
    ):
        super().__init__(message, code=code)


class GatewayTimeoutError(FailureInjectionError):
    """Simulated gateway / proxy timeout (maps to HTTP 504) (SCEN-02, SCEN-03)."""

    def __init__(
        self,
        message: str = "Gateway timed out waiting for upstream service.",
        code: str = "GATEWAY_TIMEOUT",
    ):
        super().__init__(message, code=code)


class IdempotencyConflictError(ConflictError):
    """Raised when a request with the same idempotency key is already in progress (SCEN-04)."""

    def __init__(
        self,
        message: str = "A request with this idempotency key is currently being processed.",
        code: str = "IDEMPOTENCY_IN_PROGRESS",
    ):
        super().__init__(message, code=code)


class PartialWorkflowFailureError(WorkflowExecutionError, FailureInjectionError):
    """Raised when a workflow step is deliberately halted mid-sequence (SCEN-05)."""

    def __init__(
        self,
        message: str = "Workflow execution halted at step per failure injection scenario.",
        step_name: str | None = None,
        code: str = "PARTIAL_WORKFLOW_FAILURE",
    ):
        super().__init__(message, code=code)
        self.step_name = step_name


class ConcurrentModificationError(ConflictError):
    """Raised when a concurrent mutation conflict occurs on a shared resource (SCEN-06)."""

    def __init__(
        self,
        message: str = "Concurrent modification detected on shared resource.",
        code: str = "CONCURRENT_MODIFICATION",
    ):
        super().__init__(message, code=code)


class StaleStateError(ConflictError):
    """Optimistic locking failure due to version mismatch (maps to HTTP 409) (SCEN-07)."""

    def __init__(
        self,
        message: str = "Resource was modified concurrently. Version mismatch detected.",
        current_version: int | None = None,
        provided_version: int | None = None,
        code: str = "STALE_STATE",
    ):
        super().__init__(message, code=code)
        self.current_version = current_version
        self.provided_version = provided_version


class PermissionDeniedError(EnterpriseSimError):
    """Action rejected due to unauthorized role or illegal permission (maps to HTTP 403) (SCEN-08)."""

    def __init__(
        self,
        message: str = "Insufficient permissions to perform this operation.",
        required_role: str | None = None,
        current_role: str | None = None,
        code: str = "PERMISSION_DENIED",
    ):
        super().__init__(message, code=code)
        self.required_role = required_role
        self.current_role = current_role


class ServiceUnavailableError(EnterpriseSimError):
    """Transient service or dependency failure (maps to HTTP 503) (SCEN-09)."""

    def __init__(
        self,
        message: str = "Target service temporarily unavailable.",
        retry_after: int = 30,
        code: str = "SERVICE_UNAVAILABLE",
    ):
        super().__init__(message, code=code)
        self.retry_after = retry_after


class ConflictingRecoveryError(ConflictError):
    """Competing recovery action rejected because recovery is already in progress (maps to HTTP 409) (SCEN-10)."""

    def __init__(
        self,
        message: str = "Conflicting recovery operation in progress for workflow.",
        code: str = "CONFLICTING_RECOVERY",
    ):
        super().__init__(message, code=code)


class RecoveryConflictError(ConflictError):
    """
    Selective rollback rejected because intervening committed revisions modified
    orthogonal or security-locked configuration keys (maps to HTTP 409) (IT05).
    """

    def __init__(
        self,
        message: str = "Rollback rejected due to intervening configuration revisions.",
        *,
        current_version: int | None = None,
        target_revision: int | None = None,
        conflicting_revisions: list[int] | None = None,
        conflicting_keys: list[str] | None = None,
        code: str = "RECOVERY_CONFLICT",
    ):
        super().__init__(message, code=code)
        self.current_version = current_version
        self.target_revision = target_revision
        self.conflicting_revisions = list(conflicting_revisions or [])
        self.conflicting_keys = list(conflicting_keys or [])


class PartialConfigApplyError(ServiceUnavailableError):
    """
    Multi-step service configuration rollout committed local parameter updates
    (`PARTIALLY_APPLIED`), then failed upstream dependency validation (maps to HTTP 503) (IT03).
    """

    def __init__(
        self,
        message: str = "Configuration rollout partially committed before upstream dependency failure.",
        *,
        service_id: str | None = None,
        committed_version: int | None = None,
        config_state: str = "PARTIALLY_APPLIED",
        failed_step: str = "upstream_dependency_connect",
        retry_after: int = 30,
        code: str = "PARTIAL_APPLY_ERROR",
    ):
        super().__init__(message, retry_after=retry_after, code=code)
        self.service_id = service_id
        self.committed_version = committed_version
        self.config_state = config_state
        self.failed_step = failed_step


class CanaryHealthCheckFailedError(PartialWorkflowFailureError):
    """
    Canary deployment rollout committed a `FAILED_CANARY` revision and transitioned the
    target IT service to `OUTAGE` after crashing mid-rollout health probes (maps to HTTP 500)
    (EN03).
    """

    def __init__(
        self,
        message: str = "Canary deployment health check failed mid-rollout; service transitioned to OUTAGE.",
        *,
        service_id: str | None = None,
        committed_revision: int | None = None,
        deployment_status: str = "FAILED_CANARY",
        step_name: str = "canary_health_probe",
        code: str = "CANARY_HEALTH_CHECK_FAILED",
    ):
        super().__init__(message, step_name=step_name, code=code)
        self.service_id = service_id
        self.committed_revision = committed_revision
        self.deployment_status = deployment_status


from enum import Enum
import re
from typing import TypeVar

_E = TypeVar("_E", bound=Enum)


class WarehouseCapacityExceededError(BusinessRuleViolationError):
    """Raised when put-away or transfer exceeds a warehouse's physical capacity_limit (maps to HTTP 400)."""

    def __init__(
        self,
        message: str,
        code: str = "CAPACITY_EXCEEDED",
    ):
        super().__init__(message, code=code)


class TransferConservationError(BusinessRuleViolationError):
    """Raised when warehouse transfer reconciliation violates physical stock conservation (maps to HTTP 400)."""

    def __init__(
        self,
        message: str,
        code: str = "CONSERVATION_ERROR",
    ):
        super().__init__(message, code=code)


def coerce_enum(enum_cls: type[_E], value: _E | str, field_name: str) -> _E:
    """Coerce a string or Enum value into `enum_cls`, raising clean `ValidationError` on invalid input."""
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError as exc:
            allowed = ", ".join(str(member.value) for member in enum_cls)
            raise ValidationError(
                f"Invalid {field_name} '{value}' ('{value}' is not a valid {enum_cls.__name__}); expected one of: {allowed}",
                code="ValidationError",
            ) from exc
    allowed = ", ".join(str(member.value) for member in enum_cls)
    raise ValidationError(
        f"Invalid {field_name} '{value}' ('{value}' is not a valid {enum_cls.__name__}); expected one of: {allowed}",
        code="ValidationError",
    )


def validate_bounded_text(
    value: str | None,
    *,
    field_name: str,
    max_length: int = 255,
    allow_empty: bool = False,
) -> str:
    """Validate string presence and VARCHAR length limits before SQL persistence."""
    if value is None:
        if allow_empty:
            return ""
        raise ValidationError(f"{field_name} is required", code="ValidationError")
    cleaned = value.strip()
    if not cleaned and not allow_empty:
        raise ValidationError(f"{field_name} is required and cannot be empty", code="ValidationError")
    if len(cleaned) > max_length:
        raise ValidationError(
            f"{field_name} must be at most {max_length} characters (received {len(cleaned)} characters)",
            code="ValidationError",
        )
    return cleaned


_LEAKY_DB_TOKENS_RE = re.compile(
    r"(\[SQL:|sqlalchemy\.|asyncpg\.|psycopg|DETAIL:|HINT:|CONTEXT:|Traceback \(most recent|"
    r"INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|ALTER\s+TABLE|CREATE\s+TABLE|"
    r"violates\s+(?:check|foreign\s+key|unique|not-null)\s+constraint|value\s+too\s+long\s+for\s+type)",
    flags=re.IGNORECASE,
)


def sanitize_unexpected_error_message(exc: Exception) -> str:
    """Scrub SQL statements, driver internals, constraint DDL, and tracebacks from unexpected errors."""
    raw = str(exc or "").strip()
    if not raw or _LEAKY_DB_TOKENS_RE.search(raw):
        return "Request could not be completed due to an internal persistence or validation constraint."
    if len(raw) > 300:
        return raw[:300] + "..."
    return raw


class ConcurrencyTimeoutError(FailureInjectionError):
    """Raised when a concurrency barrier, latch, or rendezvous times out."""

    def __init__(
        self,
        message: str = "Concurrency synchronization rendezvous timed out.",
        barrier_name: str | None = None,
        timeout: float | None = None,
        code: str = "CONCURRENCY_TIMEOUT",
    ):
        super().__init__(message, code=code)
        self.barrier_name = barrier_name
        self.timeout = timeout

