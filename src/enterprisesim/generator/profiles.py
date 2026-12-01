"""
EnterpriseSim Volume Scaling Profiles.

Defines target entity counts and configuration parameters for Northstar Commerce
across minimal, test, and full volume profiles.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProfileConfig:
    """Configuration specifying generation volume targets across all domain entities."""

    name: str
    num_employees: int
    num_customers: int
    num_products: int
    num_warehouses: int
    num_orders: int
    num_invoices: int
    num_tickets: int
    num_subscriptions: int
    num_it_services: int
    num_incidents: int
    num_tasks: int
    num_purchase_orders: int


PROFILES: dict[str, ProfileConfig] = {
    "minimal": ProfileConfig(
        name="minimal",
        num_employees=6,
        num_customers=10,
        num_products=10,
        num_warehouses=2,
        num_orders=20,
        num_invoices=5,
        num_tickets=3,
        num_subscriptions=2,
        num_it_services=4,
        num_incidents=2,
        num_tasks=6,
        num_purchase_orders=3,
    ),
    "test": ProfileConfig(
        name="test",
        num_employees=50,
        num_customers=100,
        num_products=50,
        num_warehouses=3,
        num_orders=250,
        num_invoices=50,
        num_tickets=30,
        num_subscriptions=20,
        num_it_services=8,
        num_incidents=8,
        num_tasks=35,
        num_purchase_orders=25,
    ),
    "full": ProfileConfig(
        name="full",
        num_employees=500,
        num_customers=10_000,
        num_products=2_000,
        num_warehouses=3,
        num_orders=25_000,
        num_invoices=5_000,
        num_tickets=3_000,
        num_subscriptions=1_000,
        num_it_services=12,
        num_incidents=100,
        num_tasks=300,
        num_purchase_orders=500,
    ),
}


def get_profile(profile: str | ProfileConfig) -> ProfileConfig:
    """Resolve a profile name or ProfileConfig instance into a validated ProfileConfig."""
    if isinstance(profile, ProfileConfig):
        return profile
    if isinstance(profile, str):
        key = profile.lower().strip()
        if key in PROFILES:
            return PROFILES[key]
        raise ValueError(
            f"Unknown profile '{profile}'. Available profiles: {list(PROFILES.keys())}"
        )
    raise TypeError(f"Expected str or ProfileConfig, got {type(profile).__name__}")
