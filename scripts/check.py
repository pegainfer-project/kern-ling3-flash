#!/usr/bin/env python3
"""Static integrity check for this kern model repository.

Checks:
  1. Valid TOML/JSON syntax for model.toml, precision.toml, kernels.toml, upstreams.json.
  2. Pinned submodule revisions in kernels.toml [upstreams.*].
  3. Pinned prebuilt cubin SHA-256 hashes in kernels.toml [prebuilt.*].
  4. File existence (and optional unmodified SHA-256) for entries in upstreams.json.
  5. `kern verify` on any generated manifests under artifacts/manifests/.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    errors: list[str] = []

    parsed_toml: dict[str, dict] = {}
    for rel in ("model.toml", "precision.toml", "kernels.toml"):
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"missing required config: {rel}")
            continue
        try:
            parsed_toml[rel] = tomllib.loads(p.read_text())
        except Exception as e:
            errors.append(f"invalid TOML in {rel}: {e}")

    upstreams_path = ROOT / "upstreams.json"
    if not upstreams_path.is_file():
        errors.append("missing upstreams.json")
    else:
        try:
            upstreams = json.loads(upstreams_path.read_text())
            for rel_file, meta in upstreams.items():
                fp = ROOT / rel_file
                if not fp.is_file():
                    errors.append(f"upstreams.json references missing file: {rel_file}")
                elif "original_sha256" in meta and "adaptation" not in meta:
                    got = sha256_file(fp)
                    if got != meta["original_sha256"]:
                        errors.append(
                            f"unannotated modification in {rel_file}: add 'adaptation' field to upstreams.json"
                        )
        except Exception as e:
            errors.append(f"invalid upstreams.json: {e}")

    kcfg = parsed_toml.get("kernels.toml", {})
    for name, info in kcfg.get("upstreams", {}).items():
        rel = info.get("path")
        rev = info.get("revision")
        if rel and rev:
            repo = ROOT / rel
            if not repo.exists():
                errors.append(f"missing submodule {name} at {rel}")
            else:
                actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
                if actual != rev:
                    errors.append(f"submodule {name} at {actual}, expected {rev}")

    for name, info in kcfg.get("prebuilt", {}).items():
        p = ROOT / info["path"]
        if not p.is_file():
            errors.append(f"missing prebuilt cubin {name}: {info['path']}")
        elif info.get("sha256") and sha256_file(p) != info["sha256"]:
            errors.append(f"prebuilt {name} sha256 mismatch")

    kern_bin = os.environ.get("KERN_BIN", "kern")
    manifests_dir = ROOT / "artifacts" / "manifests"
    if manifests_dir.is_dir() and shutil.which(kern_bin):
        for mf in sorted(manifests_dir.rglob("*.json")):
            proc = subprocess.run([kern_bin, "verify", str(mf)], capture_output=True, text=True)
            if proc.returncode != 0:
                errors.append(f"kern verify failed on {mf.relative_to(ROOT)}:\n{proc.stderr}")

    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
    print("check.py: OK")


if __name__ == "__main__":
    main()
