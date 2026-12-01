"""
Resource Management & Reset-Latency Profiling for EnterpriseSim.

Improves benchmark execution behavior when large local LLMs (e.g., 27B / 12B Ollama models)
share unified system memory with PostgreSQL 16:
1. Inspects resident Ollama models (`/api/ps`) and host unified-memory pressure (`vm_stat` / `sysctl`).
2. Explicitly unloads idle Ollama models (`keep_alive=0`) when switching model families or
   before tight PostgreSQL reset-latency benchmarks - while ensuring benchmark correctness
   Never depends on keeping any model loaded.
3. Measures sequential and parallel worker template-clone reset latency across resource conditions.
"""

from __future__ import annotations

import asyncio
import platform
import re
import statistics
import subprocess
import time
from typing import Any

import httpx

from enterprisesim.benchmark.fixtures import EpisodeDatabaseManager


def get_system_memory_snapshot() -> dict[str, Any]:
    """Capture host system RAM metrics (macOS `sysctl`/`vm_stat` with cross-platform fallback)."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "total_ram_gb": None,
        "free_or_reclaimable_gb": None,
        "wired_gb": None,
        "compressor_gb": None,
    }
    try:
        if platform.system() == "Darwin":
            mem_out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                check=True,
                capture_output=True,
                text=True,
                timeout=3.0,
            ).stdout.strip()
            total_bytes = int(mem_out)
            info["total_ram_gb"] = round(total_bytes / (1024**3), 2)

            vm_out = subprocess.run(
                ["vm_stat"],
                check=True,
                capture_output=True,
                text=True,
                timeout=3.0,
            ).stdout
            page_match = re.search(r"page size of (\d+) bytes", vm_out)
            page_size = int(page_match.group(1)) if page_match else 16384

            def _pages(label: str) -> int:
                m = re.search(rf"{re.escape(label)}:\s+(\d+)\.", vm_out)
                return int(m.group(1)) if m else 0

            free_p = _pages("Pages free")
            inactive_p = _pages("Pages inactive")
            speculative_p = _pages("Pages speculative")
            wired_p = _pages("Pages wired down")
            comp_p = _pages("Pages occupied by compressor")

            info["free_or_reclaimable_gb"] = round(
                (free_p + inactive_p + speculative_p) * page_size / (1024**3), 2
            )
            info["wired_gb"] = round(wired_p * page_size / (1024**3), 2)
            info["compressor_gb"] = round(comp_p * page_size / (1024**3), 2)
    except Exception:
        pass
    return info


async def get_ollama_loaded_models(
    base_url: str = "http://127.0.0.1:11434",
    timeout_seconds: float = 5.0,
) -> list[dict[str, Any]]:
    """Query Ollama `/api/ps` for currently resident models and their RAM/VRAM footprint."""
    try:
        async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_seconds) as client:
            resp = await client.get("/api/ps")
            if resp.status_code != 200:
                return []
            models = resp.json().get("models") or []
            return [
                {
                    "name": m.get("name") or m.get("model"),
                    "digest": m.get("digest"),
                    "size_gb": round(int(m.get("size") or 0) / (1024**3), 3),
                    "size_vram_gb": round(int(m.get("size_vram") or 0) / (1024**3), 3),
                    "expires_at": m.get("expires_at"),
                }
                for m in models
            ]
    except Exception:
        return []


async def unload_ollama_model(
    model: str,
    base_url: str = "http://127.0.0.1:11434",
    timeout_seconds: float = 15.0,
) -> bool:
    """
    Request immediate Ollama model eviction (`keep_alive=0`) to release unified RAM.
    Safe no-op returning False if Ollama is unreachable or model is not installed.
    """
    try:
        async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_seconds) as client:
            resp = await client.post(
                "/api/generate",
                json={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
            )
            return resp.status_code == 200
    except Exception:
        return False


async def unload_all_ollama_models(
    base_url: str = "http://127.0.0.1:11434",
) -> list[str]:
    """Evict all currently resident Ollama models from memory and return evicted model names."""
    loaded = await get_ollama_loaded_models(base_url=base_url)
    evicted: list[str] = []
    for m in loaded:
        name = m.get("name")
        if name and await unload_ollama_model(str(name), base_url=base_url):
            evicted.append(str(name))
    return evicted


async def warm_ollama_model(
    model: str,
    base_url: str = "http://127.0.0.1:11434",
    keep_alive: str = "5m",
    timeout_seconds: float = 120.0,
) -> bool:
    """Load an Ollama model into memory (used only for controlled co-residency profiling)."""
    try:
        async with httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout_seconds) as client:
            resp = await client.post(
                "/api/generate",
                json={"model": model, "prompt": "", "keep_alive": keep_alive, "stream": False},
            )
            return resp.status_code == 200
    except Exception:
        return False


def _summarize_latencies(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"min_ms": 0.0, "median_ms": 0.0, "mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(samples_ms)
    p95_idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return {
        "min_ms": round(ordered[0], 2),
        "median_ms": round(statistics.median(ordered), 2),
        "mean_ms": round(statistics.fmean(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "max_ms": round(ordered[-1], 2),
    }


async def measure_reset_latency_profile(
    *,
    iterations: int = 8,
    parallel_workers: int = 4,
    seed: int = 42,
    profile: str = "test",
    condition_label: str = "default",
    ollama_url: str = "http://127.0.0.1:11434",
) -> dict[str, Any]:
    """
    Measure PostgreSQL template-clone reset latency sequentially and across `parallel_workers`
    isolated worker databases, capturing resident LLM + unified-RAM state and cleaning up
    ephemeral worker databases upon completion.
    """
    loaded_models = await get_ollama_loaded_models(base_url=ollama_url)
    mem_before = get_system_memory_snapshot()

    seq_mgr = EpisodeDatabaseManager(
        seed=seed,
        profile=profile,
        worker_id="prof_seq",
        cleanup_on_exit=True,
    )
    await seq_mgr.ensure_template_ready()

    sequential_samples_ms: list[float] = []
    try:
        for _ in range(max(1, iterations)):
            ms = await seq_mgr.reset_episode_database()
            sequential_samples_ms.append(round(ms, 3))
    finally:
        await seq_mgr.cleanup_worker_database()

    worker_mgrs = [
        EpisodeDatabaseManager(
            seed=seed,
            profile=profile,
            worker_id=f"prof_w{i}",
            cleanup_on_exit=True,
        )
        for i in range(max(1, parallel_workers))
    ]
    parallel_worker_samples_ms: list[float] = []
    t0_batch = time.perf_counter()
    try:
        per_worker = await asyncio.gather(*(m.reset_episode_database() for m in worker_mgrs))
        parallel_worker_samples_ms = [round(x, 3) for x in per_worker]
        batch_wall_ms = round((time.perf_counter() - t0_batch) * 1000.0, 2)
    finally:
        await asyncio.gather(*(m.cleanup_worker_database() for m in worker_mgrs))

    return {
        "condition_label": condition_label,
        "seed": seed,
        "profile": profile,
        "iterations": max(1, iterations),
        "parallel_workers": max(1, parallel_workers),
        "ollama_loaded_models": loaded_models,
        "ollama_total_vram_gb": round(
            sum(float(m.get("size_vram_gb") or 0.0) for m in loaded_models), 3
        ),
        "system_memory": mem_before,
        "sequential_reset_ms": {
            "samples_ms": sequential_samples_ms,
            **_summarize_latencies(sequential_samples_ms),
        },
        "parallel_reset_ms": {
            "per_worker_ms": parallel_worker_samples_ms,
            "batch_wall_clock_ms": batch_wall_ms,
            **_summarize_latencies(parallel_worker_samples_ms),
        },
    }
