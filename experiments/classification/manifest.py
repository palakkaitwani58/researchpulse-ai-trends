"""Reproducibility manifest and repository-integrity snapshots (§13)."""
from __future__ import annotations

import importlib.metadata as md
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config as C
from .data import sha256

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "pytest")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_dir(root: Path = C.OUTPUT_ROOT) -> Path:
    """Create a fresh run directory; never reuse or overwrite an existing one."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"run_{stamp}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def snapshot(root: Path = C.ROOT, exclude: Path | None = None) -> dict[str, str]:
    """sha256 of every file under `root`, except excluded dirs and the run's own output dir."""
    out = {}
    exclude = exclude.resolve() if exclude else None
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        dirnames[:] = [d for d in dirnames if d not in C.SNAPSHOT_EXCLUDE_DIRS
                       and (exclude is None or (dp / d).resolve() != exclude)]
        for f in filenames:
            p = dp / f
            out[p.relative_to(root).as_posix()] = sha256(p)
    return out


def diff_snapshots(before: dict, after: dict) -> dict:
    return {"added": sorted(set(after) - set(before)),
            "removed": sorted(set(before) - set(after)),
            "changed": sorted(k for k in set(before) & set(after) if before[k] != after[k])}


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, cwd=C.ROOT, capture_output=True, text=True,
                              check=False).stdout.strip()
    except OSError as exc:  # git or pip unavailable
        return f"unavailable: {exc}"


def environment() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(), "packages": versions,
            "pip_freeze": _run([sys.executable, "-m", "pip", "freeze"]).splitlines()}


def git_info() -> dict:
    return {"commit": _run(["git", "rev-parse", "HEAD"]),
            "status_porcelain": _run(["git", "status", "--porcelain"]).splitlines()}


def seeds() -> dict:
    return {"models": C.SEED, "rf_seeds_S4": list(C.RF_SEEDS),
            "topic_bootstrap": {"seed": C.SEED, "B": C.BOOT_B},
            "random_null_monte_carlo": {"seed": C.SEED, "draws": C.MC_DRAWS},
            "label_stability": {"seed": C.SEED, "B": C.LABEL_STAB_B}}


def protocol_info() -> dict:
    return {"protocol_version": C.PROTOCOL_VERSION, "protocol_sha256": sha256(C.PROTOCOL_FILE)}


def output_hashes(run_dir: Path) -> dict:
    return {p.relative_to(run_dir).as_posix(): sha256(p)
            for p in sorted(run_dir.rglob("*")) if p.is_file() and p.name != "run_manifest.json"}
