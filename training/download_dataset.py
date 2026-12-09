"""Idempotent download of the HybridCodeAuthorship CSV parts.

Usage
-----
::

    python -m training.download_dataset            # download missing parts, verify all
    python -m training.download_dataset --force    # re-download every part
    python -m training.download_dataset --check-only

The eight CSV parts of ``CapitalOne-Research/c1-hybrid-code-authorship`` are
stored in ``data/raw/`` (git-ignored).  Every file is pinned by byte size and
git-blob sha1 (see :mod:`training.config`), so the download is reproducible and
idempotent: verified files are skipped, corrupt/partial files are re-fetched.
Raw data is never committed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from training import config

_CHUNK = 1024 * 1024
_RETRIES = 3
_TIMEOUT_SECONDS = 180


class DownloadError(RuntimeError):
    """Raised when a part cannot be downloaded or fails integrity checks."""


def git_blob_sha1(path: Path) -> str:
    """Return the git blob sha1 of ``path`` (same value GitHub reports)."""
    size = path.stat().st_size
    digest = hashlib.sha1()
    digest.update(b"blob %d\0" % size)
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_part(path: Path) -> tuple[bool, int, str]:
    """Return ``(ok, size, sha1)`` for an existing part file."""
    if not path.is_file():
        return False, -1, ""
    size = path.stat().st_size
    sha = git_blob_sha1(path)
    return True, size, sha


def check_part(path: Path) -> tuple[bool, str]:
    """Validate an existing part against the pinned size and sha1."""
    name = path.name
    expected_size = config.HCA_PART_SIZES[name]
    expected_sha = config.HCA_PART_SHA1[name]
    exists, size, sha = verify_part(path)
    if not exists:
        return False, "missing"
    if size != expected_size:
        return False, f"size mismatch: {size} != {expected_size}"
    if sha != expected_sha:
        return False, f"sha1 mismatch: {sha} != {expected_sha}"
    return True, "ok"


def download_part(name: str, *, force: bool = False) -> str:
    """Ensure one part is present and valid; return status string."""
    if name not in config.HCA_PART_SIZES:
        raise DownloadError(f"unknown dataset part: {name}")
    destination = config.DATA_RAW / name
    if not force:
        ok, reason = check_part(destination)
        if ok:
            return "skipped"
        if destination.exists():
            print(f"[download] {name}: invalid ({reason}); re-downloading", flush=True)
    url = f"{config.HCA_DATA_REPO_RAW}/{name}"
    expected_size = config.HCA_PART_SIZES[name]
    expected_sha = config.HCA_PART_SHA1[name]
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, _RETRIES + 1):
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=config.DATA_RAW, prefix=f".{name}.", suffix=".tmp", delete=False
            ) as tmp:
                tmp_path = Path(tmp.name)
                with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:
                    while True:
                        chunk = response.read(_CHUNK)
                        if not chunk:
                            break
                        tmp.write(chunk)
            ok, size, sha = verify_part(tmp_path)
            if not ok or size != expected_size:
                raise DownloadError(f"size mismatch: {size} != {expected_size}")
            if sha != expected_sha:
                raise DownloadError(f"sha1 mismatch: {sha} != {expected_sha}")
            tmp_path.replace(destination)
            print(f"[download] {name}: downloaded ({size} bytes)", flush=True)
            return "downloaded"
        except (urllib.error.URLError, TimeoutError, DownloadError, OSError) as exc:
            last_error = exc
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < _RETRIES:
                delay = 2 ** attempt
                print(
                    f"[download] {name}: attempt {attempt}/{_RETRIES} failed "
                    f"({exc}); retrying in {delay}s",
                    flush=True,
                )
                time.sleep(delay)
    raise DownloadError(f"failed to download {name}: {last_error}")


def download_all(*, force: bool = False, check_only: bool = False) -> dict[str, str]:
    """Ensure all eight parts are present; return ``{name: status}``."""
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    results: dict[str, str] = {}
    for name in config.HCA_PARTS:
        if check_only:
            ok, reason = check_part(config.DATA_RAW / name)
            results[name] = "ok" if ok else f"error: {reason}"
            continue
        results[name] = download_part(name, force=force)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify the HybridCodeAuthorship CSV parts."
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download every part even if valid"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="only verify existing files, never download",
    )
    args = parser.parse_args(argv)
    print(
        f"[download] target directory: {config.DATA_RAW} "
        f"({len(config.HCA_PARTS)} parts, "
        f"{sum(config.HCA_PART_SIZES.values()) / 1e6:.1f} MB total)",
        flush=True,
    )
    try:
        results = download_all(force=args.force, check_only=args.check_only)
    except DownloadError as exc:
        print(f"[download] ERROR: {exc}", file=sys.stderr)
        return 1
    failures = {name: status for name, status in results.items() if status.startswith("error")}
    counts: dict[str, int] = {}
    for status in results.values():
        counts[status] = counts.get(status, 0) + 1
    print(f"[download] result: {counts}", flush=True)
    if failures:
        for name, status in failures.items():
            print(f"[download] ERROR {name}: {status}", file=sys.stderr)
        return 1
    print("[download] all 8 parts present and verified", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
