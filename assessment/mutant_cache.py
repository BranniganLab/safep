#!/usr/bin/env python3
"""Reuse completed mutmut workspaces only when their inputs match exactly."""

import hashlib
import importlib.metadata
import os
from pathlib import Path
import shutil
import sys


def update_file(digest, path, name):
    digest.update(os.fsencode(name) + b"\0")
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(b"\0")


def key(workspace, assessment):
    digest = hashlib.sha256()
    digest.update(sys.version.encode() + os.fsencode(sys.executable))
    distributions = sorted((dist.metadata.get("Name", ""), dist.version)
                           for dist in importlib.metadata.distributions())
    digest.update(repr(distributions).encode())
    for name, value in sorted(os.environ.items()):
        if name not in {"PWD", "OLDPWD", "SHLVL", "_"}:
            digest.update(os.fsencode(name) + b"=" + os.fsencode(value) + b"\0")
    for path in sorted(workspace.rglob("*")):
        if path.is_file():
            update_file(digest, path, str(path.relative_to(workspace)))
    for name in ("evaluate.sh", "approval_reset.py", "mutant_cache.py"):
        update_file(digest, assessment / name, name)
    print(digest.hexdigest())


def restore(report, workspace, cache_key):
    for candidate in sorted(report.glob("workspace.*"), reverse=True):
        marker = candidate / ".mutant-cache-key"
        if candidate != workspace and marker.is_file() and marker.read_text().strip() == cache_key:
            if (candidate / "mutants").is_dir():
                shutil.copytree(candidate / "mutants", workspace / "mutants")
                print(f"Reusing mutant cache from {candidate}")
                return
    print("No matching mutant cache; generating mutants from scratch.")


def publish(workspace, cache_key):
    # The marker is written only after mutmut and its results command complete.
    marker = workspace / ".mutant-cache-key"
    temporary = workspace / ".mutant-cache-key.tmp"
    temporary.write_text(cache_key + "\n")
    temporary.replace(marker)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "key":
        key(Path(sys.argv[2]), Path(sys.argv[3]))
    elif command == "restore":
        restore(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
    elif command == "publish":
        publish(Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit(f"Unknown command: {command}")
