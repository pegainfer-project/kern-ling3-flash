#!/usr/bin/env python3
"""Self-contained kern schema v7 manifest generator skeleton.

Reads:
  - model.toml
  - precision.toml
  - build/<arch>/build_index.json (produced by scripts/build.py)
  - optional checkpoint config.json

Writes:
  - artifacts/manifests/<arch>/<profile>.json
  - optional local kern.toml pointing at artifacts/

Replace `build_manifest()` with your model's actual buffers, states, ops, and
programs during Stage 1 (kern-bringup).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


class ManifestBuilder:
    """Minimal, self-contained helper for constructing kern schema v7 manifests."""

    def __init__(self, model: str, *, topology: dict[str, Any] | None = None, chat: dict[str, Any] | None = None):
        self.doc: dict[str, Any] = {
            "schema_version": 7,
            "model": model,
            "vars": {},
            "states": {},
            "buffers": {},
            "modules": {},
            "ops": {},
            "programs": {},
        }
        if topology:
            self.doc["topology"] = topology
        if chat:
            self.doc["chat"] = chat

    def var(self, name: str, max_val: int, *, axis: str | None = None) -> None:
        entry: dict[str, Any] = {"max": max_val}
        if axis is not None:
            entry["axis"] = axis
        self.doc["vars"][name] = entry

    def state(self, name: str, **spec: Any) -> None:
        self.doc["states"][name] = spec

    def buffer(self, name: str, dtype: str, shape: list[int | str], kind: str, **extra: Any) -> None:
        entry: dict[str, Any] = {"dtype": dtype, "shape": shape, "kind": kind}
        entry.update(extra)
        self.doc["buffers"][name] = entry

    def module_from_index(self, name: str, build_index: dict[str, Any], *, mod_key: str | None = None) -> None:
        key = mod_key or name
        rec = build_index["modules"][key]
        self.doc["modules"][name] = {
            "source": Path(rec["artifact"]).name,
            "sha256": rec["sha256"],
        }

    def op(self, name: str, params: list[str], launches: list[dict[str, Any]], *, scratch: dict[str, Any] | None = None) -> None:
        imp: dict[str, Any] = {"launches": launches}
        if scratch:
            imp["scratch"] = scratch
        self.doc["ops"][name] = {"params": params, "impl": imp}

    def program(self, name: str, calls: list[dict[str, Any]], **meta: Any) -> None:
        entry = dict(meta)
        entry["calls"] = calls
        self.doc["programs"][name] = entry

    def to_dict(self) -> dict[str, Any]:
        return self.doc


def build_manifest(
    model_cfg: dict[str, Any],
    precision_cfg: dict[str, Any],
    build_index: dict[str, Any],
    profile: str,
    checkpoint_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble a valid schema v7 serving manifest for (model, arch, profile).

    TODO (kern-bringup): replace the stub ops below with the target model's real
    once/derive, prefill, decode, and optional speculative round programs.
    """
    prof = model_cfg["profiles"][profile]
    hidden_size = (checkpoint_cfg or {}).get("hidden_size", 4096)
    vocab_size = (checkpoint_cfg or {}).get("vocab_size", 32000)
    max_chunk = int(prof.get("max_chunk", 2048))
    max_seqs = int(prof.get("max_seqs", 32))
    max_context = int(prof.get("max_context", 32768))
    page_size = 16
    max_blocks = (max_context + page_size - 1) // page_size
    act_dtype = precision_cfg["compute"].get("residual", "bf16")
    norm_dtype = precision_cfg["weights"].get("norms", "bf16")

    mb = ManifestBuilder(model_cfg["model"]["name"], topology=prof.get("topology") or None)
    mb.var("tokens", max_chunk, axis="rows")
    mb.var("seqs", max_seqs, axis="groups")
    mb.state("kv", bytes_per_token=256)

    # Canonical kern serving-protocol buffers.
    mb.buffer("token_ids", "i64", ["tokens"], "input", fill="token", domain={"min": 0, "max": vocab_size - 1})
    mb.buffer("positions", "i64", ["tokens"], "input", fill="position", domain={"min": 0, "max": max_context - 1})
    mb.buffer("slot_mapping", "i64", ["tokens"], "input", fill="slot", domain={"index_into": "kv"})
    mb.buffer("block_table", "i32", ["seqs", max_blocks], "input", domain={"index_into": "kv", "stride": page_size})
    mb.buffer("seq_lens", "i32", ["seqs"], "input", fill="seq_len", domain={"min": 1, "max": max_context})
    mb.buffer("next_token", "i64", ["seqs"], "output", fill="tokens", domain={"min": 0, "max": vocab_size - 1})

    # Example model workspace & weight buffers.
    mb.buffer("hidden", act_dtype, ["tokens", hidden_size], "workspace")
    mb.buffer("hidden_norm", act_dtype, ["tokens", hidden_size], "workspace")
    mb.buffer("norm_weight", norm_dtype, [hidden_size], "weight", bind=[{"tensor": "model.norm.weight"}])

    if "example_rms_norm" in build_index.get("modules", {}):
        mb.module_from_index("example_rms_norm", build_index)
        mb.op(
            "prefill_stub",
            ["in buffer<i64>", "in buffer<i64>", "in buffer<i64>", "inout state", f"out buffer<{act_dtype}>"],
            [{"module": "example_rms_norm", "entry": "template_prefill_stub", "grid": ["tokens", 1, 1], "block": [64, 1, 1]}],
        )
        mb.op(
            "rms_norm",
            [f"in buffer<{act_dtype}>", f"in buffer<{norm_dtype}>", f"out buffer<{act_dtype}>", "i32", "f32"],
            [{"module": "example_rms_norm", "entry": "rms_norm_bf16", "grid": ["tokens", 1, 1], "block": [256, 1, 1]}],
        )
        mb.op(
            "decode_stub",
            ["in buffer<i32>", "in buffer<i32>", "in state", f"in buffer<{act_dtype}>", "out buffer<i64>"],
            [{"module": "example_rms_norm", "entry": "template_decode_stub", "grid": ["seqs", 1, 1], "block": [64, 1, 1]}],
        )

        prefill_call = {
            "label": "prefill_stub",
            "op": "prefill_stub",
            "args": [{"buf": "token_ids"}, {"buf": "positions"}, {"buf": "slot_mapping"}, {"state": "kv"}, {"buf": "hidden"}],
        }
        norm_call = {
            "label": "rms_norm",
            "op": "rms_norm",
            "args": [{"buf": "hidden"}, {"buf": "norm_weight"}, {"buf": "hidden_norm"}, {"i32": hidden_size}, {"f32": 1e-6}],
        }
        decode_call = {
            "label": "decode_stub",
            "op": "decode_stub",
            "args": [{"buf": "seq_lens"}, {"buf": "block_table"}, {"state": "kv"}, {"buf": "hidden_norm"}, {"buf": "next_token"}],
        }
        mb.program("prefill", [prefill_call, norm_call], batch={"groups": 1, "rows": "tokens"})
        mb.program("decode", [prefill_call, norm_call, decode_call], batch={"groups": max_seqs, "rows": 1}, graph=True)
    return mb.to_dict()


def write_kern_toml(
    manifest_rel: str,
    kernels_rel: str,
    checkpoint: str | None,
    profile: str,
) -> None:
    lines = [
        "gpu = 0",
        "capacity = 4096",
        "",
        f"[targets.{profile}]",
        f"manifest = {json.dumps(manifest_rel)}",
        f"kernels = {json.dumps(kernels_rel)}",
    ]
    if checkpoint:
        lines.append(f"weights = [{json.dumps(checkpoint)}]")
        tok = Path(checkpoint) / "tokenizer.json"
        if tok.is_file():
            lines.append(f"tokenizer = {json.dumps(str(tok))}")
    (ROOT / "kern.toml").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arch", default="", help="Target SM arch (default from model.toml)")
    ap.add_argument("--profile", default="serve", help="Profile key under [profiles.*] in model.toml")
    ap.add_argument("--checkpoint", default="", help="Optional path to HuggingFace checkpoint dir")
    ap.add_argument("--out", default="", help="Override output manifest path")
    ap.add_argument("--write-kern-toml", action="store_true", help="Write local kern.toml for this target")
    ap.add_argument("--no-verify", action="store_true", help="Skip `kern verify` check")
    ap.add_argument("--kern-bin", default=os.environ.get("KERN_BIN", "kern"))
    args = ap.parse_args()

    model_cfg = tomllib.loads((ROOT / "model.toml").read_text())
    precision_cfg = tomllib.loads((ROOT / "precision.toml").read_text())
    arch = args.arch or model_cfg["targets"]["default_arch"]

    index_path = ROOT / "build" / arch / "build_index.json"
    if not index_path.is_file():
        raise SystemExit(f"missing {index_path.relative_to(ROOT)}; run scripts/build.py --arch {arch} first")
    build_index = json.loads(index_path.read_text())

    checkpoint_cfg = None
    if args.checkpoint:
        cfg_file = Path(args.checkpoint) / "config.json"
        if cfg_file.is_file():
            checkpoint_cfg = json.loads(cfg_file.read_text())

    manifest = build_manifest(model_cfg, precision_cfg, build_index, args.profile, checkpoint_cfg)

    out_path = (
        Path(args.out)
        if args.out
        else ROOT / "artifacts" / "manifests" / arch / f"{args.profile}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out_path}")

    if args.write_kern_toml:
        rel_manifest = os.path.relpath(out_path, ROOT)
        rel_kernels = os.path.relpath(ROOT / "artifacts" / "kernels" / arch, ROOT)
        write_kern_toml(rel_manifest, rel_kernels, args.checkpoint or None, args.profile)

    if not args.no_verify:
        if shutil.which(args.kern_bin):
            subprocess.run([args.kern_bin, "verify", str(out_path)], check=True)
        else:
            print(f"note: `{args.kern_bin}` not on PATH; skipped `kern verify`")


if __name__ == "__main__":
    main()
