"""
EnterpriseSim Deterministic Company Generator Package.

Provides research-grade synthetic virtual enterprise data generation for Northstar Commerce,
RFC 5869 HKDF hierarchical seed branching, volume scaling profiles, and post-generation
referential integrity and invariant validation.
"""

from enterprisesim.generator.engine import CompanyGenerator
from enterprisesim.generator.profiles import PROFILES, ProfileConfig, get_profile
from enterprisesim.generator.seed_tree import DeterministicPRNG, SeedTree
from enterprisesim.generator.validator import (
    CheckDetail,
    CompanyValidator,
    ValidationError,
    ValidationReport,
)

__all__ = [
    "CompanyGenerator",
    "CompanyValidator",
    "DeterministicPRNG",
    "PROFILES",
    "ProfileConfig",
    "SeedTree",
    "ValidationError",
    "ValidationReport",
    "CheckDetail",
    "get_profile",
]
