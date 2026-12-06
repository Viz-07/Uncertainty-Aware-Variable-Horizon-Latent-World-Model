#!/usr/bin/env python3
"""Prepare worldmodels Colab canary assets locally on Windows/Linux before uploading to Drive.

Runs all CPU/network-heavy stages locally so paid Colab GPU runtime is spent only on
V-JEPA encoding, pooler training, predictor training, and validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_ENV = "visual-cube-single-play-v0"
DEFAULT_REF = "v0.1.0-canary-7"
DEFAULT_VJEPA_REPO_URL = "https://github.com/facebookresearch/vjepa2.git"
DEFAULT_CHECKPOINT_NAME = "vjepa2_1_vitb_dist_vitG_384.pt"
MANIFEST_VERSION = 1


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_local_environment() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "torch"):
        try:
            module = __import__(pkg)
            versions[pkg] = getattr(module, "__version__", "unknown")
        except ImportError as exc:
            raise RuntimeError(
                f"Missing required local package '{pkg}'. "
                "Activate the repo .venv or install with `pip install -e .`."
            ) from exc
    return versions


def _is_memmap_complete(memmap_root: Path, env: str) -> bool:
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


def prepare_ogbench_local(
    repo_root: Path,
    env: str,
    raw_dir: Path,
    memmap_dir: Path,
    report_path: Path,
    *,
    force: bool = False,
) -> None:
    if not force and _is_memmap_complete(memmap_dir, env):
        print(f"[skip] memmap dataset already complete at {memmap_dir}")
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    memmap_dir.mkdir(parents=True, exist_ok=True)
    env_vars = os.environ.copy()
    src_path = str(repo_root / "src")
    existing_pp = env_vars.get("PYTHONPATH", "")
    env_vars["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path
    cmd = [
        sys.executable,
        "-m",
        "worldmodels",
        "prepare-ogbench",
        "--env",
        env,
        "--dataset-dir",
        str(raw_dir),
        "--memmap-dir",
        str(memmap_dir),
        "--output",
        str(report_path),
    ]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=repo_root, env=env_vars, check=True)


def clone_vjepa2_local(vjepa_dir: Path, repo_url: str) -> None:
    if (vjepa_dir / "hubconf.py").is_file():
        print(f"[skip] vjepa2 already cloned at {vjepa_dir}")
        return
    if vjepa_dir.exists() and any(vjepa_dir.iterdir()):
        raise FileExistsError(f"Non-empty vjepa2 target without hubconf.py: {vjepa_dir}")
    vjepa_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1", repo_url, str(vjepa_dir)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def export_repo_archive(repo_root: Path, ref: str, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "-C", str(repo_root), "archive", "--format=tar.gz", "-o", str(archive_path), ref]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def validate_vjepa_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    import torch

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"V-JEPA checkpoint not found: {checkpoint_path}")
    print(f"[check] verifying {checkpoint_path} with torch.load(weights_only=True)...", flush=True)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("V-JEPA checkpoint must load as a dict/mapping")
    keys = list(payload.keys())
    del payload
    return {"keys": keys, "weights_only_ok": True}


def _record_file(base_dir: Path, file_path: Path, category: str) -> dict[str, Any]:
    rel = file_path.relative_to(base_dir).as_posix()
    return {
        "path": rel,
        "category": category,
        "size_bytes": file_path.stat().st_size,
        "sha256": sha256_file(file_path),
    }


def build_manifest(
    staging_dir: Path,
    env: str,
    *,
    checkpoint_rel: str | None = None,
    archive_rel: str | None = None,
    include_vjepa_repo: bool = True,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []

    memmap_root = staging_dir / "data" / "ogbench-mmap"
    for split_dir_name in (env, f"{env}-val"):
        split_dir = memmap_root / split_dir_name
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing memmap directory: {split_dir}")
        for file_path in sorted(split_dir.iterdir()):
            if file_path.is_file() and not file_path.name.endswith(".partial"):
                entries.append(_record_file(staging_dir, file_path, "ogbench_mmap"))

    if include_vjepa_repo:
        vjepa_dir = staging_dir / "vjepa2"
        if not (vjepa_dir / "hubconf.py").is_file():
            raise FileNotFoundError(f"Missing vjepa2/hubconf.py in {vjepa_dir}")
        for file_path in sorted(vjepa_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if ".git" in file_path.parts or "__pycache__" in file_path.parts:
                continue
            entries.append(_record_file(staging_dir, file_path, "vjepa2_repo"))

    if checkpoint_rel is not None:
        ckpt_path = staging_dir / checkpoint_rel
        entries.append(_record_file(staging_dir, ckpt_path, "vjepa_checkpoint"))

    if archive_rel is not None:
        arch_path = staging_dir / archive_rel
        entries.append(_record_file(staging_dir, arch_path, "repo_archive"))

    total_bytes = sum(item["size_bytes"] for item in entries)
    return {
        "manifest_version": MANIFEST_VERSION,
        "env": env,
        "total_files": len(entries),
        "total_bytes": total_bytes,
        "files": entries,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--staging-dir", type=Path, default=repo_root / "colab_staging")
    parser.add_argument("--raw-dir", type=Path, default=repo_root / "data" / "ogbench")
    parser.add_argument("--env", default=DEFAULT_ENV)
    parser.add_argument("--ref", default=DEFAULT_REF)
    parser.add_argument(
        "--vjepa-checkpoint",
        type=Path,
        default=None,
        help=f"Optional local path to {DEFAULT_CHECKPOINT_NAME} to verify and include in manifest.",
    )
    parser.add_argument("--skip-vjepa2-clone", action="store_true")
    parser.add_argument("--export-repo-archive", action="store_true")
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate environment and print planned actions only.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    versions = check_local_environment()
    print(f"Environment OK: {versions}")

    staging_dir: Path = args.staging_dir.resolve()
    memmap_dir = staging_dir / "data" / "ogbench-mmap"
    vjepa_dir = staging_dir / "vjepa2"
    report_path = staging_dir / "prepare-ogbench.json"

    if args.dry_run:
        print(f"[dry-run] repo_root={args.repo_root}")
        print(f"[dry-run] staging_dir={staging_dir}")
        print(f"[dry-run] raw_dir={args.raw_dir}")
        print(f"[dry-run] memmap_dir={memmap_dir}")
        print(f"[dry-run] env={args.env}, ref={args.ref}")
        print(f"[dry-run] clone_vjepa2={not args.skip_vjepa2_clone}, export_archive={args.export_repo_archive}")
        return 0

    staging_dir.mkdir(parents=True, exist_ok=True)
    prepare_ogbench_local(
        args.repo_root,
        args.env,
        args.raw_dir,
        memmap_dir,
        report_path,
        force=args.force_prepare,
    )

    if not args.skip_vjepa2_clone:
        clone_vjepa2_local(vjepa_dir, DEFAULT_VJEPA_REPO_URL)

    archive_rel: str | None = None
    if args.export_repo_archive:
        archive_name = f"repo-{args.ref.replace('/', '_')}.tar.gz"
        export_repo_archive(args.repo_root, args.ref, staging_dir / archive_name)
        archive_rel = archive_name

    checkpoint_rel: str | None = None
    if args.vjepa_checkpoint is not None:
        ckpt = args.vjepa_checkpoint.expanduser().resolve()
        validate_vjepa_checkpoint(ckpt)
        target_ckpt = staging_dir / "weights" / ckpt.name
        target_ckpt.parent.mkdir(parents=True, exist_ok=True)
        if ckpt != target_ckpt and (not target_ckpt.is_file() or target_ckpt.stat().st_size != ckpt.stat().st_size):
            import shutil

            print(f"[copy] {ckpt} -> {target_ckpt}", flush=True)
            shutil.copy2(ckpt, target_ckpt)
        checkpoint_rel = target_ckpt.relative_to(staging_dir).as_posix()

    manifest = build_manifest(
        staging_dir,
        args.env,
        checkpoint_rel=checkpoint_rel,
        archive_rel=archive_rel,
        include_vjepa_repo=not args.skip_vjepa2_clone,
    )
    manifest_path = staging_dir / "colab_upload_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    gib = manifest["total_bytes"] / (1024**3)
    print(f"\nManifest written: {manifest_path} ({manifest['total_files']} files, {gib:.2f} GiB)")
    print("Upload the contents of staging_dir to Google Drive at MyDrive/worldmodels-canary/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
