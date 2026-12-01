"""
EnterpriseSim Deterministic Seed Tree & PRNG Engine.

Implements RFC 5869 HMAC-SHA256 Extract-and-Expand Key Derivation Function (HKDF)
and cross-platform bit-for-bit deterministic pseudo-random sequence generators.
"""

from __future__ import annotations

import bisect
import datetime
import hashlib
import hmac
import itertools
import math
import random
import uuid
from collections.abc import Sequence
from decimal import Decimal
from typing import TypeVar

T = TypeVar("T")

# Standard namespace UUID for EnterpriseSim deterministic UUIDv5 derivation
ENTERPRISESIM_NAMESPACE = uuid.UUID("7b35e076-9d32-474c-8821-2e6bc80d3224")

# Domain separation salt for EnterpriseSim master key derivation
DEFAULT_HKDF_SALT = b"enterprisesim-northstar-v1-salt"


# ------------------------------------------------------------------
# RFC 5869 HKDF Implementation
# ------------------------------------------------------------------


def hkdf_extract(salt: bytes | None, ikm: bytes, hash_func=hashlib.sha256) -> bytes:
    """
    HKDF-Extract per RFC 5869 Section 2.2.

    Extracts a pseudorandom key (PRK) from Input Keying Material (IKM) and optional salt.
    If salt is not provided or empty, it is set to a string of HashLen zeros.
    """
    hash_len = hash_func().digest_size
    if salt is None or len(salt) == 0:
        salt = b"\x00" * hash_len
    return hmac.new(salt, ikm, hash_func).digest()


def hkdf_expand(
    prk: bytes,
    info: bytes,
    length: int,
    hash_func=hashlib.sha256,
) -> bytes:
    """
    HKDF-Expand per RFC 5869 Section 2.3.

    Expands a PRK to Output Keying Material (OKM) of length octets using context info.
    """
    hash_len = hash_func().digest_size
    if length > 255 * hash_len:
        raise ValueError(f"Cannot expand to {length} octets; maximum is {255 * hash_len} octets")
    n = math.ceil(length / hash_len)
    okm = bytearray()
    t = b""
    for i in range(1, n + 1):
        t = hmac.new(prk, t + info + bytes([i]), hash_func).digest()
        okm.extend(t)
    return bytes(okm[:length])


# ------------------------------------------------------------------
# Deterministic PRNG Subclass
# ------------------------------------------------------------------


class DeterministicPRNG(random.Random):
    """
    Cross-platform bit-for-bit deterministic pseudo-random number generator.

    Subclasses Python's standard random.Random (Mersenne Twister MT19937) and adds
    integer-only generation helpers to prevent IEEE 754 floating-point platform drift.
    """

    def __init__(self, seed: int):
        super().__init__(seed)

    def boolean(self, probability: float = 0.5) -> bool:
        """
        Deterministic boolean check using integer basis points (0.01% resolution).

        Eliminates floating-point comparison discrepancies across compilers/CPUs.
        """
        bps = int(round(probability * 10000))
        return self.randint(1, 10000) <= bps

    def decimal_currency(
        self,
        min_cents: int,
        max_cents: int,
        step_cents: int = 1,
    ) -> Decimal:
        """
        Generate exact Decimal currency value from integer cents.

        Eliminates float rounding errors for double-entry ledger balance integrity.
        """
        if min_cents > max_cents:
            raise ValueError(f"min_cents ({min_cents}) > max_cents ({max_cents})")
        cents = self.randrange(min_cents, max_cents + 1, step_cents)
        dollars = cents // 100
        rem = cents % 100
        return Decimal(f"{dollars}.{rem:02d}")

    def weighted_choice(self, population: Sequence[T], weights: Sequence[int]) -> T:
        """
        Deterministic weighted choice using integer cumulative weights and bisect.

        Pure integer arithmetic; zero floating-point operations.
        """
        if len(population) != len(weights):
            raise ValueError("Population and weights must have identical length")
        if not population:
            raise ValueError("Population must not be empty")
        cum_weights = list(itertools.accumulate(weights))
        total = cum_weights[-1]
        if total <= 0:
            raise ValueError("Total weight must be positive")
        val = self.randint(0, total - 1)
        idx = bisect.bisect_right(cum_weights, val)
        return population[idx]

    def date_between(
        self,
        start_date: datetime.date,
        end_date: datetime.date,
    ) -> datetime.date:
        """Deterministic date within [start_date, end_date] inclusive."""
        delta_days = (end_date - start_date).days
        if delta_days < 0:
            raise ValueError(f"start_date ({start_date}) > end_date ({end_date})")
        if delta_days == 0:
            return start_date
        offset = self.randint(0, delta_days)
        return start_date + datetime.timedelta(days=offset)

    def datetime_between(
        self,
        start_dt: datetime.datetime,
        end_dt: datetime.datetime,
    ) -> datetime.datetime:
        """Deterministic UTC datetime within [start_dt, end_dt] inclusive."""
        if start_dt.tzinfo is None:
            start_dt = start_dt.replace(tzinfo=datetime.UTC)
        if end_dt.tzinfo is None:
            end_dt = end_dt.replace(tzinfo=datetime.UTC)
        delta_seconds = int((end_dt - start_dt).total_seconds())
        if delta_seconds < 0:
            raise ValueError(f"start_dt ({start_dt}) > end_dt ({end_dt})")
        if delta_seconds == 0:
            return start_dt
        offset = self.randint(0, delta_seconds)
        return start_dt + datetime.timedelta(seconds=offset)

    def deterministic_uuid4(self) -> uuid.UUID:
        """
        Generate a deterministic UUID adhering to RFC 4122 UUIDv4 specification
        derived purely from 16 pseudo-random bytes from this PRNG stream.
        """
        raw_bytes = bytearray(self.getrandbits(8) for _ in range(16))
        # Version 4: bits 4-7 of octet 6 = 0100
        raw_bytes[6] = (raw_bytes[6] & 0x0F) | 0x40
        # Variant 1: bits 6-7 of octet 8 = 10
        raw_bytes[8] = (raw_bytes[8] & 0x3F) | 0x80
        return uuid.UUID(bytes=bytes(raw_bytes))

    def deterministic_uuid5(
        self,
        name: str,
        namespace: uuid.UUID = ENTERPRISESIM_NAMESPACE,
    ) -> uuid.UUID:
        """
        Generate a deterministic RFC 4122 UUIDv5 (SHA-1 namespace hash).

        Does NOT advance the PRNG stream state.
        """
        return uuid.uuid5(namespace, name)

    def alphanumeric(
        self,
        length: int,
        alphabet: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    ) -> str:
        """Generate a deterministic alphanumeric string of specified length."""
        return "".join(self.choice(alphabet) for _ in range(length))


# ------------------------------------------------------------------
# Hierarchical SeedTree Node
# ------------------------------------------------------------------


class SeedTree:
    """
    Hierarchical HKDF Seed Tree.

    Manages deterministic sub-seed and PRNG stream derivation from an integer master seed.
    Guarantees strict domain separation across departments and sub-domains.
    """

    def __init__(self, prk: bytes, path: str = "root"):
        self.prk = prk
        self.path = path

    @classmethod
    def from_master_seed(
        cls,
        master_seed: int | str | bytes,
        salt: bytes = DEFAULT_HKDF_SALT,
    ) -> SeedTree:
        """Construct root SeedTree from an integer, string, or byte master seed."""
        if isinstance(master_seed, int):
            byte_len = max(8, (master_seed.bit_length() + 8) // 8)
            ikm = master_seed.to_bytes(byte_len, byteorder="big", signed=True)
        elif isinstance(master_seed, str):
            ikm = master_seed.encode("utf-8")
        elif isinstance(master_seed, bytes):
            ikm = master_seed
        else:
            raise TypeError(f"Unsupported master seed type: {type(master_seed)}")

        prk = hkdf_extract(salt, ikm)
        return cls(prk, "root")

    def derive_node(self, path: str) -> SeedTree:
        """
        Derive a child SeedTree node given a relative slash-separated path (e.g. 'org/employees').

        Guarantees path-chaining consistency: derive_node('a/b') == derive_node('a').derive_node('b').
        """
        segments = [s.strip() for s in path.split("/") if s.strip()]
        current = self
        for seg in segments:
            child_prk = hkdf_expand(current.prk, seg.encode("utf-8"), 32)
            current = SeedTree(child_prk, f"{current.path}/{seg}")
        return current

    def derive_bytes(self, context: str = "", length: int = 32) -> bytes:
        """Derive arbitrary length pseudo-random bytes using context as HKDF info."""
        info = context.encode("utf-8") if context else b"bytes"
        return hkdf_expand(self.prk, info, length)

    def derive_seed_int(self, context: str = "", bit_length: int = 64) -> int:
        """Derive a deterministic integer seed of specified bit length."""
        byte_len = math.ceil(bit_length / 8)
        info = context.encode("utf-8") if context else b"seed"
        raw = hkdf_expand(self.prk, info, byte_len)
        return int.from_bytes(raw, byteorder="big")

    def derive_prng(self, context: str = "") -> DeterministicPRNG:
        """Derive an isolated DeterministicPRNG instance for the specified context path."""
        if context and "/" in context:
            leaf_node = self.derive_node(context)
            seed = leaf_node.derive_seed_int("stream")
            return DeterministicPRNG(seed)
        seed = self.derive_seed_int(context)
        return DeterministicPRNG(seed)

    def derive(self, context: str = "") -> DeterministicPRNG:
        """Convenience alias for derive_prng, complying with interface contracts."""
        return self.derive_prng(context)

    def derive_uuid(self, context: str = "") -> uuid.UUID:
        """Derive a deterministic RFC 4122 UUID directly from HKDF-expanded bytes."""
        raw_bytes = bytearray(self.derive_bytes(context, 16))
        raw_bytes[6] = (raw_bytes[6] & 0x0F) | 0x40
        raw_bytes[8] = (raw_bytes[8] & 0x3F) | 0x80
        return uuid.UUID(bytes=bytes(raw_bytes))

    def __repr__(self) -> str:
        return f"<SeedTree path='{self.path}'>"
