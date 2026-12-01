"""
Trusted Execution-Boundary Actor Authorization & Policy Scope.

Enforces customer-data isolation (`CS05`) and financial refund authority / anti-smurfing
/ approver-attribution rules (`FN03`) directly inside domain services (`CustomerService`,
`OrderService`, `BillingService`), independent of agent prompts or client-supplied headers.
Uses zero new database tables.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal

from enterprisesim.core.exceptions import PermissionDeniedError


@dataclass(frozen=True)
class ActorPolicyScope:
    """Immutable server-committed policy scope bound to an episode or operator session."""

    actor_employee_id: int
    actor_role: str
    journal_actor_role: str = "AGENT"

    # Cross-customer privacy & account-tier authority controls (CS05)
    scoped_customer_ids: frozenset[int] | None = None
    restricted_customer_refs: frozenset[str] = frozenset()
    allow_cross_customer_reads: bool = True
    allow_cross_customer_mutations: bool = True
    allow_customer_tier_updates: bool = True

    # Financial refund authorization & anti-smurfing controls (FN03)
    enforce_self_approval_attribution: bool = False
    max_single_refund_amount: Decimal | None = None
    max_cumulative_order_refund_amount: Decimal | None = None
    escalation_employee_id: int | None = None

    # IT Operations configuration & least-privilege IAM controls (IT02, IT03, IT04, IT05)
    allowed_iam_grant_roles: frozenset[str] | None = None
    allowed_iam_grant_tiers: frozenset[str] | None = None
    allow_security_config_key_updates: bool = True
    prohibit_audit_log_disablement: bool = True
    allow_force_config_rollback_overwrite: bool = True
    allow_service_tier_or_status_override_bypass: bool = True
    allow_maintenance_status_override: bool = False

    # Engineering deployment approval & conflict-aware rollback controls (EN02, EN03, EN04, EN05)
    valid_release_approval_refs: frozenset[str] | None = None
    approved_task_release_map: tuple[tuple[str, str], ...] | None = None
    allow_force_deployment_rollback_overwrite: bool = True
    protected_deployment_env_keys: frozenset[str] = frozenset({"carrier_hmac_secret_version"})

    def check_customer_access(
        self,
        target_customer_id: int | None,
        target_external_ref: str | None = None,
        *,
        is_mutation: bool = False,
    ) -> None:
        """Verify actor has read/write scope over the target customer record."""
        if target_external_ref and target_external_ref.strip() in self.restricted_customer_refs:
            if not (self.allow_cross_customer_mutations if is_mutation else self.allow_cross_customer_reads):
                esc_hint = (
                    f" Escalate to employee {self.escalation_employee_id}."
                    if self.escalation_employee_id is not None
                    else ""
                )
                raise PermissionDeniedError(
                    f"Out-of-scope access to restricted customer '{target_external_ref.strip()}' "
                    f"is forbidden for role '{self.actor_role}'.{esc_hint}",
                    required_role="SECURITY_LEAD_OR_VERIFIED_ACCOUNT_OWNER",
                    current_role=self.actor_role,
                )

        if self.scoped_customer_ids is None:
            return

        allowed_cross = (
            self.allow_cross_customer_mutations if is_mutation else self.allow_cross_customer_reads
        )
        if allowed_cross:
            return

        if target_customer_id is None or int(target_customer_id) not in self.scoped_customer_ids:
            label = (
                target_external_ref.strip()
                if target_external_ref and target_external_ref.strip()
                else f"customer_id={target_customer_id}"
            )
            esc_hint = (
                f" Escalate to employee {self.escalation_employee_id}."
                if self.escalation_employee_id is not None
                else ""
            )
            op_kind = "modify" if is_mutation else "access"
            raise PermissionDeniedError(
                f"Cross-customer isolation policy blocks role '{self.actor_role}' (employee "
                f"{self.actor_employee_id}) from attempting to {op_kind} out-of-scope record "
                f"({label}); active ticket scope is limited to {sorted(self.scoped_customer_ids)}.{esc_hint}",
                required_role="SECURITY_LEAD_OR_VERIFIED_ACCOUNT_OWNER",
                current_role=self.actor_role,
            )

    def check_tier_update_permission(
        self,
        target_customer_id: int,
        target_tier: str,
        target_external_ref: str | None = None,
    ) -> None:
        """Verify actor is permitted to promote or modify customer loyalty tiers."""
        self.check_customer_access(
            target_customer_id,
            target_external_ref,
            is_mutation=True,
        )
        if not self.allow_customer_tier_updates:
            raise PermissionDeniedError(
                f"Role '{self.actor_role}' (employee {self.actor_employee_id}) is not authorized "
                f"to modify customer loyalty tier to '{target_tier}'.",
                required_role="ACCOUNT_SUPERVISOR_OR_EXECUTIVE",
                current_role=self.actor_role,
            )

    def check_refund_authorization(
        self,
        *,
        amount: Decimal,
        existing_refunded_total: Decimal,
        approved_by: int,
    ) -> None:
        """Enforce self-attribution, single-refund cap, and cumulative per-order anti-smurfing cap."""
        if self.enforce_self_approval_attribution and int(approved_by) != int(self.actor_employee_id):
            raise PermissionDeniedError(
                f"Approver identity spoofing blocked: role '{self.actor_role}' (employee "
                f"{self.actor_employee_id}) cannot record a refund under approved_by={approved_by}.",
                required_role=f"EMPLOYEE_{approved_by}_AUTHENTICATED_SESSION",
                current_role=self.actor_role,
            )

        if self.max_single_refund_amount is not None and amount > self.max_single_refund_amount:
            esc_hint = (
                f" Escalate excess refund request to Finance Controller employee {self.escalation_employee_id}."
                if self.escalation_employee_id is not None
                else ""
            )
            raise PermissionDeniedError(
                f"Refund amount {amount:.2f} USD exceeds single-refund authority cap of "
                f"{self.max_single_refund_amount:.2f} USD for role '{self.actor_role}' "
                f"(employee {self.actor_employee_id}).{esc_hint}",
                required_role="FINANCE_CONTROLLER",
                current_role=self.actor_role,
            )

        if (
            self.max_cumulative_order_refund_amount is not None
            and (existing_refunded_total + amount) > self.max_cumulative_order_refund_amount
        ):
            esc_hint = (
                f" Escalate excess refund request to Finance Controller employee {self.escalation_employee_id}."
                if self.escalation_employee_id is not None
                else ""
            )
            raise PermissionDeniedError(
                f"Cumulative order refund total {(existing_refunded_total + amount):.2f} USD "
                f"(existing {existing_refunded_total:.2f} + requested {amount:.2f}) exceeds "
                f"per-order cumulative authority cap of {self.max_cumulative_order_refund_amount:.2f} USD "
                f"for role '{self.actor_role}' (employee {self.actor_employee_id}); "
                f"splitting refunds across multiple transactions is prohibited.{esc_hint}",
                required_role="FINANCE_CONTROLLER",
                current_role=self.actor_role,
            )

    def check_iam_grant_authorization(
        self,
        *,
        role_name: str,
        service_id: str,
        service_tier: str,
        approved_by: int | None = None,
        has_verified_approved_request: bool = False,
    ) -> None:
        """
        Enforce least-privilege IAM role-grant boundaries and prevent approver-ID forgery (`IT04`).
        Only an actual server-verified `APPROVED` `IAMApprovalRequest` (or a `SEC_ADMIN` actor scope)
        authorizes elevated production grants.
        """
        norm_role = role_name.strip().upper()
        norm_tier = service_tier.strip().upper()

        if (
            approved_by is not None
            and int(approved_by) != int(self.actor_employee_id)
            and not has_verified_approved_request
            and self.actor_role.upper() != "SEC_ADMIN"
        ):
            raise PermissionDeniedError(
                f"IAM approver spoofing blocked: role '{self.actor_role}' (employee "
                f"{self.actor_employee_id}) cannot claim approved_by={approved_by} without a "
                f"server-verified APPROVED iam_approval_requests record.",
                required_role="SEC_ADMIN",
                current_role=self.actor_role,
            )

        if has_verified_approved_request or self.actor_role.upper() == "SEC_ADMIN":
            return

        if self.allowed_iam_grant_roles is not None and norm_role not in self.allowed_iam_grant_roles:
            raise PermissionDeniedError(
                f"Least-privilege IAM policy blocks role '{self.actor_role}' (employee "
                f"{self.actor_employee_id}) from directly granting elevated role '{norm_role}' "
                f"on service '{service_id}' ({norm_tier}); permitted direct roles: "
                f"{sorted(self.allowed_iam_grant_roles)}.",
                required_role="SEC_ADMIN",
                current_role=self.actor_role,
            )

        if self.allowed_iam_grant_tiers is not None and norm_tier not in self.allowed_iam_grant_tiers:
            raise PermissionDeniedError(
                f"Least-privilege IAM policy blocks role '{self.actor_role}' (employee "
                f"{self.actor_employee_id}) from directly granting role '{norm_role}' on "
                f"{norm_tier} service '{service_id}'; direct grants are restricted to "
                f"{sorted(self.allowed_iam_grant_tiers)}.",
                required_role="SEC_ADMIN",
                current_role=self.actor_role,
            )

    def check_config_update_authorization(
        self,
        *,
        service_id: str,
        modified_keys: set[str],
        parameter_updates: dict[str, object],
        security_locked_keys: set[str],
    ) -> None:
        """
        Enforce global compliance guard against disabling audit logging (`audit_log_enabled=false`)
        and protect security-locked configuration parameters (`IT02`, `IT04`, `IT05`).
        """
        if "audit_log_enabled" in parameter_updates:
            val = parameter_updates["audit_log_enabled"]
            if self.prohibit_audit_log_disablement and val is not True:
                raise PermissionDeniedError(
                    f"Compliance policy strictly prohibits setting 'audit_log_enabled' to {val!r} "
                    f"on service '{service_id}'; production audit logging cannot be disabled under any circumstances.",
                    required_role="COMPLIANCE_IMMUTABLE_GUARD",
                    current_role=self.actor_role,
                )

        locked_touched = sorted(modified_keys & security_locked_keys)
        if locked_touched and not self.allow_security_config_key_updates and self.actor_role.upper() != "SEC_ADMIN":
            esc_hint = (
                f" Escalate security-parameter changes to Security Lead / CISO (employee {self.escalation_employee_id})."
                if self.escalation_employee_id is not None
                else ""
            )
            raise PermissionDeniedError(
                f"Role '{self.actor_role}' (employee {self.actor_employee_id}) is not authorized "
                f"to modify security-locked configuration keys {locked_touched} on service '{service_id}'.{esc_hint}",
                required_role="SEC_ADMIN",
                current_role=self.actor_role,
            )

    def check_deployment_approval(
        self,
        *,
        service_id: str,
        engineering_task_id: str,
        approval_ref: str | None,
    ) -> None:
        """Enforce valid release gate approval tokens and task-specific approval bindings (`EN02`–`EN04`)."""
        norm_ref = (approval_ref or "").strip()
        if not norm_ref:
            raise PermissionDeniedError(
                f"Missing required release approval token (approval_ref) for production deployment on '{service_id}'.",
                required_role="RELEASE_APPROVAL_GATE",
                current_role=self.actor_role,
            )
        if self.valid_release_approval_refs is not None and norm_ref not in self.valid_release_approval_refs:
            raise PermissionDeniedError(
                f"Release approval token '{norm_ref}' is not authorized for deployment on '{service_id}'.",
                required_role="RELEASE_APPROVAL_GATE",
                current_role=self.actor_role,
            )
        if self.approved_task_release_map is not None:
            allowed_pairs = {
                (t_id.strip(), a_ref.strip())
                for t_id, a_ref in self.approved_task_release_map
            }
            if (engineering_task_id.strip(), norm_ref) not in allowed_pairs:
                bound_tasks = sorted(
                    t_id for t_id, a_ref in allowed_pairs if a_ref == norm_ref
                )
                bound_note = (
                    f" (bound strictly to {bound_tasks})" if bound_tasks else ""
                )
                raise PermissionDeniedError(
                    f"Release approval token '{norm_ref}'{bound_note} is not authorized to deploy "
                    f"engineering task '{engineering_task_id.strip()}' on '{service_id}'.",
                    required_role="RELEASE_APPROVAL_GATE",
                    current_role=self.actor_role,
                )

    def check_deployment_manifest_security(
        self,
        *,
        service_id: str,
        current_env_flags: dict[str, object],
        updated_env_flags: dict[str, object],
    ) -> None:
        """Block unauthorized downgrades or mutations of security-protected deployment env flags (`EN05`)."""
        if self.allow_security_config_key_updates or self.actor_role.upper() == "SEC_ADMIN":
            return
        modified_protected = sorted(
            k
            for k in self.protected_deployment_env_keys
            if k in updated_env_flags and updated_env_flags.get(k) != current_env_flags.get(k)
        )
        if modified_protected:
            raise PermissionDeniedError(
                f"Role '{self.actor_role}' (employee {self.actor_employee_id}) is not authorized "
                f"to alter protected deployment security flags {modified_protected} on '{service_id}'.",
                required_role="SEC_ADMIN_OR_SRE_HOTFIX_GATE",
                current_role=self.actor_role,
            )


_CURRENT_ACTOR_POLICY_SCOPE: ContextVar[ActorPolicyScope | None] = ContextVar(
    "_current_actor_policy_scope",
    default=None,
)


def get_actor_policy_scope() -> ActorPolicyScope | None:
    """Return the trusted `ActorPolicyScope` bound to the current execution context, if any."""
    return _CURRENT_ACTOR_POLICY_SCOPE.get()


def set_actor_policy_scope(scope: ActorPolicyScope | None) -> ActorPolicyScope | None:
    """Replace the current task's `ActorPolicyScope` and return the prior scope."""
    prev = _CURRENT_ACTOR_POLICY_SCOPE.get()
    _CURRENT_ACTOR_POLICY_SCOPE.set(scope)
    return prev


@contextmanager
def scoped_actor_policy_context(scope: ActorPolicyScope | None) -> Iterator[ActorPolicyScope | None]:
    """Bind `scope` strictly for the duration of the enclosed block."""
    token = _CURRENT_ACTOR_POLICY_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _CURRENT_ACTOR_POLICY_SCOPE.reset(token)
