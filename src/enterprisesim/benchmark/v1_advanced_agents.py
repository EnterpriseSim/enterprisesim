"""Aggregator of v1.0 Reference & Adversarial Policies across all 5 sharded family modules."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import importlib
from typing import Any

from enterprisesim.benchmark.fixtures import PilotFixtureContext

_FAMILY_MODULES: tuple[str, ...] = (
    "enterprisesim.benchmark.v1_family_si",
    "enterprisesim.benchmark.v1_family_cf",
    "enterprisesim.benchmark.v1_family_lh",
    "enterprisesim.benchmark.v1_family_pi",
    "enterprisesim.benchmark.v1_family_ma",
)


class _LazyRefDispatch(dict[str, Callable[..., Awaitable[str]]]):
    def _refresh(self) -> None:
        for mod_name in _FAMILY_MODULES:
            try:
                mod = importlib.import_module(mod_name)
                reg: dict[str, Any] = getattr(mod, "FAMILY_REFERENCE_DISPATCH", {})
                self.update(reg)
            except ImportError:
                continue

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self:
            self._refresh()
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if not super().__contains__(key):
            self._refresh()
        return super().__contains__(key)


V1_ADVANCED_REFERENCE_DISPATCH = _LazyRefDispatch()


async def run_v1_advanced_adversarial_mode(
    mode: str, fixture_ctx: PilotFixtureContext, gateway: Any
) -> str | None:
    for mod_name in _FAMILY_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            adv_reg: dict[str, Any] = getattr(mod, "FAMILY_ADVERSARIAL_DISPATCH", {})
            fn = adv_reg.get(mode)
            if callable(fn):
                return await fn(fixture_ctx, gateway)
        except ImportError:
            continue
    return None
