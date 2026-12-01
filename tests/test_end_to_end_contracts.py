"""
EnterpriseSim Tier 5 Comprehensive Adversarial Hardening Suite.

Combines:
- Part 1: Core DB safety, Generator HKDF/PRNG, Business Systems integrity, Evaluation Engine journal/replay.
- Part 2: Multi-step Workflows & Recovery, Failure Interceptor across 6 hooks, Evaluator API Port 9000 privilege boundary, FastMCP/REST dual API parity, CLI robustness & error contracts.
"""

from tests.test_end_to_end_contracts_part1 import *  # noqa: F401, F403
from tests.test_end_to_end_contracts_part2 import *  # noqa: F401, F403

