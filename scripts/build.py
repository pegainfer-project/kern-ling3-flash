#!/usr/bin/env python3
"""Incremental, reproducible AOT cubin builder for kern model packages.

Reads `kernels.toml`, compiles changed CUDA (.cu), Triton AOT ([dsl.*]), CuTe DSL
([cute_dsl.*]), and copies pinned [prebuilt.*] cubins into:
  - build/<sm>/build_index.json       (entry symbols, SHA-256, ABI metadata, smem)
  - artifacts/kernels/<sm>/<mod>-<sha12>.cubin

Reproducibility:
  Invokes `nvcc` from repository root with `-Xcicc --orig_src_path_name,<relpath>`
  so cubin bytes do not depend on where the repository is cloned.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def detect_sm() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0].strip()
        major, minor = out.split(".")
        sm = f"sm_{major}{minor}"
        if int(major) >= 9:
            sm += "a"
        return sm
    except Exception:
        return ""


def parse_sm_num(arch: str) -> int:
    m = re.search(r"(\d+)", arch)
    if not m:
        raise ValueError(f"cannot parse SM number from arch: {arch!r}")
    return int(m.group(1))


def inspect_cubin(cubin_path: Path, cuobjdump: str) -> dict[str, Any]:
    """Extract kernel entry names and static resource usage via cuobjdump."""
    entries: dict[str, dict[str, Any]] = {}
    if not shutil.which(cuobjdump):
        return entries
    proc = subprocess.run(
        [cuobjdump, "-res-usage", str(cubin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return entries
    cur = None
    for line in proc.stdout.splitlines():
        m = re.match(r"\s*Function\s+([^\s:]+)\s*:", line)
        if m:
            cur = m.group(1)
            entries[cur] = {}
            continue
        if cur:
            for key, pat in (
                ("registers", r"REG:(\d+)"),
                ("stack_bytes", r"STACK:(\d+)"),
                ("shared_bytes", r"SHARED:(\d+)"),
                ("local_bytes", r"LOCAL:(\d+)"),
            ):
                rm = re.search(pat, line)
                if rm:
                    entries[cur][key] = int(rm.group(1))
    return entries


def input_fingerprint(
    source_path: Path,
    arch: str,
    cmd: list[str],
    include_dirs: list[Path],
    probe_path: Path | None = None,
) -> str:
    h = hashlib.sha256()
    h.update(arch.encode())
    h.update("\0".join(cmd).encode())
    h.update(source_path.read_bytes())
    if probe_path and probe_path.exists():
        h.update(probe_path.read_bytes())
    # Hash local headers inside source/ so header edits invalidate cache.
    src_dir = ROOT / "source"
    if src_dir.is_dir():
        for hdr in sorted(src_dir.rglob("*.cuh")) + sorted(src_dir.rglob("*.h")):
            h.update(str(hdr.relative_to(ROOT)).encode())
            h.update(hdr.read_bytes())
    for inc in include_dirs:
        if inc.is_dir():
            h.update(os.path.relpath(inc, ROOT).encode())
    return h.hexdigest()


def check_upstreams(cfg: dict[str, Any]) -> None:
    for name, info in cfg.get("upstreams", {}).items():
        rev = info.get("revision")
        rel = info.get("path")
        if not rev or not rel:
            continue
        repo = ROOT / rel
        if not repo.exists():
            raise SystemExit(f"missing upstream submodule {name} at {rel}")
        actual = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        if actual != rev:
            raise SystemExit(
                f"upstream {name} revision mismatch: expected {rev}, got {actual}"
            )


def stage_cubin(src: Path, name: str, digest: str, artifacts_dir: Path) -> Path:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    staged = artifacts_dir / f"{name}-{digest[:12]}.cubin"
    # Prune superseded cubins for this exact module (regex avoids prefix collisions like `moe` vs `moe-route`).
    pat = re.compile(rf"^{re.escape(name)}-[0-9a-f]{{12}}\.cubin$")
    for old in artifacts_dir.iterdir():
        if old.is_file() and old.name != staged.name and pat.match(old.name):
            old.unlink(missing_ok=True)
    if not staged.exists() or sha256_file(staged) != digest:
        shutil.copyfile(src, staged)
    return staged


def build_cuda_module(
    name: str,
    entry: dict[str, Any],
    cfg: dict[str, Any],
    arch: str,
    nvcc: str,
    cuobjdump: str,
    build_dir: Path,
    artifacts_dir: Path,
    prev_index: dict[str, Any],
    force: bool,
) -> tuple[str, dict[str, Any]]:
    rel_src = entry["source"]
    src_path = ROOT / rel_src
    if not src_path.is_file():
        raise FileNotFoundError(f"missing kernel source: {rel_src}")

    flag_key = entry.get("flags", "plain")
    flags = list(cfg.get("flags", {}).get(flag_key, []))
    flags.extend(entry.get("extra_flags", []))
    for d in entry.get("defines", []):
        flags.append(f"-D{d}")

    inc_dirs: list[Path] = []
    inc_flags: list[str] = []
    inc_map = cfg.get("includes", {})
    for inc_key in entry.get("includes", []):
        paths = inc_map.get(inc_key, [inc_key])
        for p in paths:
            inc_dirs.append(ROOT / p)
            inc_flags.append(f"-I{p}")

    out_ptx = build_dir / f"{name}.ptx"
    out_cubin = build_dir / f"{name}.cubin"
    ptxas_log = build_dir / f"{name}.ptxas.log"
    ptx_cmd = [
        nvcc,
        *flags,
        f"-arch={arch}",
        "-ptx",
        "-Xcicc",
        f"--orig_src_path_name,{rel_src}",
        *inc_flags,
        "-o",
        str(out_ptx.relative_to(ROOT)),
        rel_src,
    ]
    asm_flags: list[str] = []
    i = 0
    while i < len(flags):
        fl = flags[i]
        if fl in ("-lineinfo", "-G") or fl.startswith(("-O", "--maxrregcount", "-maxrregcount")):
            asm_flags.append(fl)
        elif fl in ("-Xptxas", "--ptxas-options") and i + 1 < len(flags):
            asm_flags.extend([fl, flags[i + 1]])
            i += 1
        elif fl.startswith(("-Xptxas=", "--ptxas-options=")):
            asm_flags.append(fl)
        i += 1
    cubin_cmd = [
        nvcc,
        *asm_flags,
        f"-arch={arch}",
        "-cubin",
        "-Xptxas=-v",
        "-o",
        str(out_cubin.relative_to(ROOT)),
        str(out_ptx.relative_to(ROOT)),
    ]
    probe_rel = entry.get("probe")
    probe_path = (ROOT / probe_rel) if probe_rel else None
    fp = input_fingerprint(src_path, arch, ptx_cmd + cubin_cmd, inc_dirs, probe_path)

    prev = prev_index.get(name)
    if (
        not force
        and prev
        and prev.get("fingerprint") == fp
        and out_cubin.is_file()
        and sha256_file(out_cubin) == prev.get("sha256")
    ):
        staged = stage_cubin(out_cubin, name, prev["sha256"], artifacts_dir)
        record = dict(prev)
        record["artifact"] = str(staged.relative_to(ROOT))
        return name, record

    proc1 = subprocess.run(ptx_cmd, cwd=ROOT, capture_output=True, text=True)
    if proc1.returncode != 0:
        ptxas_log.write_text(proc1.stderr)
        raise RuntimeError(
            f"nvcc -ptx failed for {name}:\n{proc1.stdout}\n{proc1.stderr}"
        )

    # Strip absolute repo-root prefixes from PTX `.file` directives so `-lineinfo`
    # cubin hashes never depend on the clone / worktree directory path.
    root_prefix = str(ROOT.resolve()) + "/"
    ptx_text = out_ptx.read_text(encoding="utf-8", errors="surrogateescape")
    ptx_clean = re.sub(
        r'^([ \t]*\.file[ \t]+\d+[ \t]+")' + re.escape(root_prefix),
        r"\1",
        ptx_text,
        flags=re.MULTILINE,
    )
    if ptx_clean != ptx_text:
        out_ptx.write_text(ptx_clean, encoding="utf-8", errors="surrogateescape")

    proc2 = subprocess.run(cubin_cmd, cwd=ROOT, capture_output=True, text=True)
    ptxas_log.write_text(proc1.stderr + proc2.stderr)
    if proc2.returncode != 0:
        raise RuntimeError(
            f"nvcc -cubin failed for {name}:\n{proc2.stdout}\n{proc2.stderr}"
        )

    abi_meta: dict[str, Any] = {}
    if probe_rel:
        probe_bin = build_dir / f"{name}_probe"
        probe_cmd = [
            nvcc,
            *flags,
            *inc_flags,
            "-o",
            str(probe_bin.relative_to(ROOT)),
            probe_rel,
        ]
        subprocess.run(probe_cmd, cwd=ROOT, check=True)
        probe_out = subprocess.check_output([str(probe_bin)], cwd=ROOT, text=True)
        abi_meta = json.loads(probe_out)

    digest = sha256_file(out_cubin)
    staged = stage_cubin(out_cubin, name, digest, artifacts_dir)
    record = {
        "kind": "cuda",
        "source": rel_src,
        "sha256": digest,
        "fingerprint": fp,
        "cubin": str(out_cubin.relative_to(ROOT)),
        "artifact": str(staged.relative_to(ROOT)),
        "ptxas_log": str(ptxas_log.relative_to(ROOT)),
        "entries": inspect_cubin(out_cubin, cuobjdump),
        "abi": abi_meta,
    }
    return name, record


def build_triton_modules(
    cfg: dict[str, Any],
    arch: str,
    build_dir: Path,
    artifacts_dir: Path,
    cuobjdump: str,
) -> dict[str, dict[str, Any]]:
    dsl_cfg = cfg.get("dsl", {})
    if not dsl_cfg:
        return {}
    import triton  # type: ignore
    from triton.backends.compiler import GPUTarget  # type: ignore
    from triton.compiler import ASTSource  # type: ignore

    want_ver = cfg.get("toolchain", {}).get("triton")
    if want_ver and triton.__version__ != want_ver:
        raise SystemExit(
            f"Triton version mismatch: expected {want_ver}, got {triton.__version__}"
        )

    sm_num = parse_sm_num(arch)
    target = GPUTarget("cuda", sm_num, 32)
    results: dict[str, dict[str, Any]] = {}

    for group_name, entry in dsl_cfg.items():
        mod_path = ROOT / entry["module"]
        spec_fn_name = entry.get("spec_fn", "triton_specs")
        mod_spec = importlib.util.spec_from_file_location(group_name, mod_path)
        assert mod_spec and mod_spec.loader
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        specs = getattr(mod, spec_fn_name)()
        for item in specs:
            kname = item["name"]
            compiled = triton.compile(
                ASTSource(
                    item["kernel"],
                    signature=item["signature"],
                    constexprs=item.get("constants", {}),
                    attrs=item.get("attrs", {}),
                ),
                target=target,
                options=item.get("options", {}),
            )
            cubin_bytes = compiled.asm["cubin"]
            out_cubin = build_dir / f"{kname}.cubin"
            out_cubin.write_bytes(cubin_bytes)
            digest = sha256_bytes(cubin_bytes)
            staged = stage_cubin(out_cubin, kname, digest, artifacts_dir)
            meta = getattr(compiled, "metadata", None)
            results[kname] = {
                "kind": "triton_aot",
                "source": entry["module"],
                "sha256": digest,
                "cubin": str(out_cubin.relative_to(ROOT)),
                "artifact": str(staged.relative_to(ROOT)),
                "entry": getattr(meta, "name", kname) if meta else kname,
                "shared_mem": getattr(meta, "shared", 0) if meta else 0,
                "num_warps": item.get("num_warps", 4),
                "entries": inspect_cubin(out_cubin, cuobjdump),
            }
    return results


def build_cute_dsl_modules(
    cfg: dict[str, Any],
    arch: str,
    build_dir: Path,
    artifacts_dir: Path,
    cuobjdump: str,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for name, entry in cfg.get("cute_dsl", {}).items():
        script = ROOT / entry["script"]
        out_cubin = build_dir / entry.get("output", f"{name}.cubin")
        subprocess.run(
            [sys.executable, str(script), str(out_cubin), "--arch", arch],
            cwd=ROOT,
            check=True,
        )
        digest = sha256_file(out_cubin)
        staged = stage_cubin(out_cubin, name, digest, artifacts_dir)
        results[name] = {
            "kind": "cute_dsl",
            "source": entry["script"],
            "sha256": digest,
            "cubin": str(out_cubin.relative_to(ROOT)),
            "artifact": str(staged.relative_to(ROOT)),
            "entries": inspect_cubin(out_cubin, cuobjdump),
        }
    return results


def stage_prebuilt_modules(
    cfg: dict[str, Any],
    artifacts_dir: Path,
    cuobjdump: str,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for name, entry in cfg.get("prebuilt", {}).items():
        src = ROOT / entry["path"]
        if not src.is_file():
            raise FileNotFoundError(f"missing prebuilt cubin: {entry['path']}")
        digest = sha256_file(src)
        want = entry.get("sha256")
        if want and digest != want:
            raise SystemExit(
                f"prebuilt {name} sha256 mismatch: expected {want}, got {digest}"
            )
        staged = stage_cubin(src, name, digest, artifacts_dir)
        results[name] = {
            "kind": "prebuilt",
            "source": entry["path"],
            "sha256": digest,
            "cubin": entry["path"],
            "artifact": str(staged.relative_to(ROOT)),
            "entries": inspect_cubin(src, cuobjdump),
        }
    return results


def expected_sha(spec: dict[str, Any], arch: str) -> str:
    raw = spec.get("sha256")
    if isinstance(raw, dict):
        return str(raw.get(arch, ""))
    return str(raw or "")


def pin_hashes(modules: dict[str, dict[str, Any]], arch: str) -> None:
    path = ROOT / "kernels.toml"
    text = path.read_text()
    for name, rec in modules.items():
        if rec.get("kind") != "cuda":
            continue
        digest = rec["sha256"]
        hdr = rf'(\[kernels\.["\']?{re.escape(name)}["\']?\][^\[]*?\n[ \t]*)'
        # 1a. Update existing uncommented arch entry: sha256 = { ..., sm_120a = "..." }
        pat_arch = re.compile(
            rf'{hdr}(sha256\s*=\s*\{{[^}}]*?\b{re.escape(arch)}\s*=\s*")[^"]*(")',
            re.DOTALL,
        )
        new_text, count = pat_arch.subn(rf'\g<1>\g<2>{digest}\g<3>', text, count=1)
        if count:
            text = new_text
            continue
        # 1b. Append new arch into existing uncommented inline table: sha256 = { ... }
        pat_table = re.compile(
            rf'{hdr}(sha256\s*=\s*\{{)([^}}]*?)(\s*\}})',
            re.DOTALL,
        )
        m = pat_table.search(text)
        if m:
            inner = m.group(3).strip().rstrip(",")
            sep = ", " if inner else ""
            repl = f'{m.group(1)}{m.group(2)} {inner}{sep}{arch} = "{digest}" }}'
            text = text[: m.start()] + repl + text[m.end() :]
            continue
        # 2. Update existing uncommented scalar entry: sha256 = "..."
        pat_scalar = re.compile(
            rf'{hdr}(sha256\s*=\s*")[^"]*(")',
            re.DOTALL,
        )
        new_text, count = pat_scalar.subn(rf'\g<1>\g<2>{digest}\g<3>', text, count=1)
        if count:
            text = new_text
            continue
        # 3. Insert per-arch inline table right under [kernels.<name>] if unpinned.
        pat_hdr = re.compile(rf'(\[kernels\.["\']?{re.escape(name)}["\']?\]\n)')
        text = pat_hdr.sub(rf'\g<1>sha256 = {{ {arch} = "{digest}" }}\n', text, count=1)
    path.write_text(text)


def default_arch_from_model_toml() -> str:
    mp = ROOT / "model.toml"
    if not mp.is_file():
        return ""
    return str(tomllib.loads(mp.read_text()).get("targets", {}).get("default_arch", ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="", help="Target SM arch (e.g. sm_120a, sm_103a)")
    ap.add_argument("--nvcc", default=os.environ.get("NVCC", "nvcc"))
    ap.add_argument("--cuobjdump", default=os.environ.get("CUOBJDUMP", "cuobjdump"))
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--force", action="store_true", help="Rebuild all modules ignoring cache")
    ap.add_argument("--pin", action="store_true", help="Update pinned sha256 entries in kernels.toml")
    ap.add_argument("--verify-sha", action="store_true", help="Fail if built sha256 != kernels.toml sha256")
    ap.add_argument("--only", nargs="*", help="Build only named CUDA kernel modules")
    args = ap.parse_args()

    cfg = tomllib.loads((ROOT / "kernels.toml").read_text())
    arch = (
        args.arch
        or cfg.get("toolchain", {}).get("default_arch")
        or default_arch_from_model_toml()
        or detect_sm()
    )
    if not arch:
        raise SystemExit("cannot determine --arch; pass --arch sm_XXa")

    want_nvcc = cfg.get("toolchain", {}).get("nvcc", "")
    if want_nvcc:
        nvcc_ver = subprocess.check_output([args.nvcc, "--version"], text=True)
        if want_nvcc not in nvcc_ver:
            raise SystemExit(f"nvcc version {want_nvcc!r} not found in:\n{nvcc_ver}")

    check_upstreams(cfg)

    build_dir = ROOT / "build" / arch
    artifacts_dir = ROOT / "artifacts" / "kernels" / arch
    build_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    index_path = build_dir / "build_index.json"
    prev_index = (
        json.loads(index_path.read_text()).get("modules", {})
        if index_path.is_file()
        else {}
    )

    cuda_specs = cfg.get("kernels", {})
    if args.only:
        missing = [k for k in args.only if k not in cuda_specs]
        if missing:
            raise SystemExit(f"unknown kernel modules: {missing}")
        cuda_specs = {k: cuda_specs[k] for k in args.only}

    modules: dict[str, dict[str, Any]] = dict(prev_index) if args.only else {}
    if cuda_specs:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [
                pool.submit(
                    build_cuda_module,
                    name,
                    spec,
                    cfg,
                    arch,
                    args.nvcc,
                    args.cuobjdump,
                    build_dir,
                    artifacts_dir,
                    prev_index,
                    args.force,
                )
                for name, spec in cuda_specs.items()
            ]
            for fut in futs:
                name, rec = fut.result()
                modules[name] = rec

    if not args.only:
        modules.update(build_triton_modules(cfg, arch, build_dir, artifacts_dir, args.cuobjdump))
        modules.update(build_cute_dsl_modules(cfg, arch, build_dir, artifacts_dir, args.cuobjdump))
        modules.update(stage_prebuilt_modules(cfg, artifacts_dir, args.cuobjdump))
        # Remove orphaned cubins from removed modules on full builds.
        active = {Path(rec["artifact"]).name for rec in modules.values() if "artifact" in rec}
        for f in artifacts_dir.glob("*.cubin"):
            if f.name not in active:
                f.unlink(missing_ok=True)

    if args.verify_sha:
        for name, spec in cfg.get("kernels", {}).items():
            want = expected_sha(spec, arch)
            if want and name in modules and modules[name]["sha256"] != want:
                raise SystemExit(
                    f"sha256 mismatch for {name} ({arch}): expected {want}, got {modules[name]['sha256']}"
                )

    if args.pin:
        pin_hashes(modules, arch)

    index_doc = {
        "arch": arch,
        "modules": dict(sorted(modules.items())),
    }
    index_path.write_text(json.dumps(index_doc, indent=2) + "\n")
    print(f"built {len(modules)} module(s) for {arch} -> {artifacts_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
