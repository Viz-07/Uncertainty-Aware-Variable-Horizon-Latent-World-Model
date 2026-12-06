#!/usr/bin/env python3
"""Validate uploaded Google Drive assets against colab_upload_manifest.json and stage to local SSD."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_memmap_complete(memmap_root: Path, env: str) -> bool:
    for split_dir_name in (env, f"{env}-val"):
        meta_path = memmap_root / split_dir_name / "dataset.json"
        if not meta_path.is_file():
            return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        if not meta.get("complete", False):
            return False
        for array_name in meta.get("arrays", {}):
            if not (memmap_root / split_dir_name / f"{array_name}.npy").is_file():
                return False
    return True


def verify_manifest(
    drive_root: Path,
    manifest_path: Path,
    *,
    verify_hashes: bool = False,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    missing: list[str] = []
    size_mismatches: list[dict[str, Any]] = []
    hash_mismatches: list[dict[str, Any]] = []

    for entry in files:
        rel_path = entry["path"]
        target = drive_root / rel_path
        if not target.is_file():
            missing.append(rel_path)
            continue
        actual_size = target.stat().st_size
        expected_size = int(entry["size_bytes"])
        if actual_size != expected_size:
            size_mismatches.append(
                {"path": rel_path, "expected": expected_size, "actual": actual_size}
            )
            continue
        if verify_hashes:
            actual_hash = sha256_file(target)
            expected_hash = entry["sha256"]
            if actual_hash != expected_hash:
                hash_mismatches.append(
                    {"path": rel_path, "expected": expected_hash, "actual": actual_hash}
                )

    ok = not missing and not size_mismatches and not hash_mismatches
    if not ok:
        raise RuntimeError(
            "Uploaded Drive files failed manifest validation: "
            f"missing={len(missing)} ({missing[:5]}), "
            f"size_mismatches={len(size_mismatches)} ({size_mismatches[:3]}), "
            f"hash_mismatches={len(hash_mismatches)} ({hash_mismatches[:3]})"
        )
    return {
        "manifest_version": manifest.get("manifest_version"),
        "verified_files": len(files),
        "verify_hashes": verify_hashes,
        "env": manifest.get("env"),
    }


def _copy_if_needed(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return False
    tmp = dst.with_name(f"{dst.name}.staging")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return True


def stage_assets_to_local(
    drive_root: Path,
    stage_root: Path,
    *,
    env: str,
    checkpoint_path: Path,
) -> dict[str, Path]:
    stage_root.mkdir(parents=True, exist_ok=True)
    copied = 0

    staged_ckpt = stage_root / "weights" / checkpoint_path.name
    if _copy_if_needed(checkpoint_path, staged_ckpt):
        copied += 1

    drive_vjepa = drive_root / "vjepa2"
    staged_vjepa: Path | None = None
    if (drive_vjepa / "hubconf.py").is_file():
        staged_vjepa = stage_root / "vjepa2"
        for src in drive_vjepa.rglob("*"):
            if not src.is_file() or ".git" in src.parts or "__pycache__" in src.parts:
                continue
            rel = src.relative_to(drive_vjepa)
            if _copy_if_needed(src, staged_vjepa / rel):
                copied += 1

    drive_mmap = drive_root / "data" / "ogbench-mmap"
    staged_mmap = stage_root / "data" / "ogbench-mmap"
    if is_memmap_complete(drive_mmap, env):
        for split_dir_name in (env, f"{env}-val"):
            src_dir = drive_mmap / split_dir_name
            dst_dir = staged_mmap / split_dir_name
            for src in src_dir.iterdir():
                if src.is_file() and not src.name.endswith(".partial") and _copy_if_needed(src, dst_dir / src.name):
                    copied += 1

    print(f"Staged assets to {stage_root} ({copied} file(s) copied)", flush=True)
    return {
        "checkpoint": staged_ckpt,
        "vjepa_repo": staged_vjepa if staged_vjepa is not None else drive_vjepa,
        "memmap_dir": staged_mmap if is_memmap_complete(staged_mmap, env) else drive_mmap,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--stage-root", type=Path, default=None)
    parser.add_argument("--env", default="visual-cube-single-play-v0")
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    drive_root = args.drive_root.resolve()
    manifest_path = args.manifest or (drive_root / "colab_upload_manifest.json")
    if manifest_path.is_file():
        summary = verify_manifest(drive_root, manifest_path, verify_hashes=args.verify_hashes)
        print(f"Manifest OK: {json.dumps(summary)}")
    else:
        print(f"[info] No manifest at {manifest_path}; skipping manifest check.")
    if args.stage_root is not None:
        ckpt = args.checkpoint or (drive_root / "weights" / "vjepa2_1_vitb_dist_vitG_384.pt")
        stage_assets_to_local(drive_root, args.stage_root.resolve(), env=args.env, checkpoint_path=ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
