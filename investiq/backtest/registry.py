"""Run registry (task 2.6, backtest side): one folder per run under `reports/`.

`reports/<UTC timestamp>-<short git sha>-<kind>/config.json` records what is needed to reproduce the run: the
config, the git commit of the code, whether the working tree had uncommitted changes, and a SHA-256 of the data.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parent  # git is asked about the code's repo, not the current directory


@dataclass(frozen=True)
class RunDir:
    path: Path
    config: dict  # what was written to config.json


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args], cwd=_CODE_DIR, capture_output=True, text=True, timeout=30, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def data_hash(files: Iterable[Path], root: Path) -> str:
    """SHA-256 over the sorted names (relative to `root`) and the bytes of `files`."""
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        name = path.relative_to(root).as_posix().encode()
        digest.update(len(name).to_bytes(8, "big") + name)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def new_run(
    kind: str,
    config: dict,
    data_dir: Path,
    root: Path = Path("reports"),
    data_files: Iterable[Path] | None = None,
) -> RunDir:
    """Create the run folder and write config.json. `data_files` defaults to every Parquet file under `data_dir`."""
    data_dir = Path(data_dir)
    files = list(data_files) if data_files is not None else list(data_dir.rglob("*.parquet"))
    sha = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    now = datetime.now(UTC)
    record = {
        "kind": kind,
        "created_utc": now.isoformat(timespec="seconds"),
        "git_sha": sha or "unknown",
        "git_dirty": None if status is None else bool(status),
        "data_hash": data_hash(files, data_dir),
        "data_files": sorted(p.relative_to(data_dir).as_posix() for p in files),
        "config": config,
    }
    short = (sha or "unknown")[:7]
    base = Path(root) / f"{now:%Y%m%dT%H%M%SZ}-{short}-{kind}"
    path, n = base, 1
    while True:
        try:
            path.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            n += 1
            path = base.with_name(f"{base.name}-{n}")
    (path / "config.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    return RunDir(path, record)
