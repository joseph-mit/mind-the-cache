"""Download, verify and locate the external inputs: checkpoint, tokenizer, orders and FID statistics.

Nothing here touches the network unless :func:`prepare` is called. Each download goes to a
temporary file in the destination folder, is checked against the digest recorded for the
published experiments, and is then moved into place in one rename.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Asset:
    name: str
    filename: str
    sha256: Optional[str]
    huggingface_repo: Optional[str] = None
    url: Optional[str] = None
    git_blob_sha1: Optional[str] = None
    terms: str = ""


ASSETS = {
    "checkpoint": Asset(
        "checkpoint", "lpd_l_256.pth",
        "5e7c1d996ff7bba4d43ad3315d8b77876dbaf8759b5fd6e007a9e27a60a4d2cd",
        huggingface_repo="mit-han-lab/lpd_l_256",
        terms="LPD-L-256 weights from MIT HAN Lab; see the model card on Hugging Face."),
    "tokenizer": Asset(
        "tokenizer", "vq_ds16_c2i.pt",
        "109aa8afb2cf3761eec23cdc8644154cb498f5ab7eef2a35264d25e5e0499f7d",
        huggingface_repo="FoundationVision/LlamaGen",
        terms="LlamaGen VQ tokenizer from FoundationVision; see the model card on Hugging Face."),
    "orders": Asset(
        "orders", "res256_steps20_repulsion2.json",
        "254aad99f03a04121c693f8b7a9187696b730bacd24ddd53c8c0ca6625015e0f",
        huggingface_repo="mit-han-lab/lpd_orders",
        terms="Locality-aware generation orders released with LPD."),
    "orders_32": Asset(
        "orders_32", "res256_steps32_repulsion2.json",
        "c1690e8ad572f2b3f1b287f0c5c6407c54f8f631749c2e8097ffe4bf79cc12ca",
        huggingface_repo="mit-han-lab/lpd_orders",
        terms="Locality-aware generation orders released with LPD."),
    "fid_stats": Asset(
        "fid_stats", "adm_in256_stats.npz", None,
        url="https://github.com/mit-han-lab/lpd/raw/main/fid_stats/adm_in256_stats.npz",
        git_blob_sha1="1da4c17607fe959d54999fd098105649a0c05e15",
        terms="ImageNet 256 reference statistics distributed in the LPD repository."),
}
REQUIRED = ("checkpoint", "tokenizer", "orders", "orders_32")
MANIFEST_NAME = "assets.json"


def default_home() -> Path:
    """``$MIND_THE_CACHE_HOME``, or ``~/.cache/mind-the-cache``."""
    env = os.environ.get("MIND_THE_CACHE_HOME")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "mind-the-cache"


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path) -> str:
    """The object ID Git assigns to a file: SHA-1 over a ``blob <size>\\0`` header and the bytes."""
    path = Path(path)
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(asset: Asset, path) -> None:
    if asset.sha256 and sha256_file(path) != asset.sha256:
        raise ValueError(f"{path} does not match the recorded SHA-256 for {asset.name}")
    if asset.git_blob_sha1 and git_blob_sha1(path) != asset.git_blob_sha1:
        raise ValueError(f"{path} does not match the recorded Git blob for {asset.name}")


def _fetch(asset: Asset, destination: Path) -> None:
    """Download to a temporary file beside ``destination``, verify, then rename."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=destination.parent, prefix=f".{asset.filename}.")
    os.close(handle)
    temporary = Path(temporary)
    try:
        if asset.huggingface_repo:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as error:
                raise RuntimeError("Install the assets extra: pip install 'mind-the-cache[assets]'") from error
            cached = hf_hub_download(asset.huggingface_repo, asset.filename, token=False)
            shutil.copyfile(cached, temporary)
        else:
            with urllib.request.urlopen(asset.url) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
        verify(asset, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(home=None, names=REQUIRED, local: Optional[dict] = None) -> Path:
    """Install verified assets under ``home`` and write ``assets.json``; returns its path.

    ``local`` maps asset names to files you already have. They are verified and copied
    instead of downloaded.
    """
    home = Path(home) if home else default_home()
    local = local or {}
    manifest_path = home / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    for name in names:
        asset = ASSETS[name]
        destination = home / name / asset.filename
        if name in local:
            verify(asset, local[name])
            if Path(local[name]).resolve() != destination.resolve():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local[name], destination)
        elif destination.is_file():
            verify(asset, destination)
        else:
            _fetch(asset, destination)
        manifest[name] = str(destination.relative_to(home))
    home.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, manifest_path)
    return manifest_path


def resolve(manifest=None, names=REQUIRED, check: bool = False) -> dict:
    """Absolute paths for ``names`` from an asset manifest (default: the one in :func:`default_home`).

    Relative entries are resolved against the manifest's folder. With ``check`` every file
    is hashed again, which takes a few seconds for the checkpoint.
    """
    path = Path(manifest) if manifest else default_home() / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"No asset manifest at {path}. Run: mind-the-cache prepare")
    entries = json.loads(path.read_text())
    missing = [name for name in names if name not in entries]
    if missing:
        raise KeyError(f"{path} lacks {', '.join(missing)}. Run: mind-the-cache prepare")
    paths = {name: (path.parent / entries[name]).resolve() for name in names}
    absent = [str(p) for p in paths.values() if not p.is_file()]
    if absent:
        raise FileNotFoundError("Asset manifest points to missing files: " + ", ".join(absent))
    if check:
        for name, file in paths.items():
            verify(ASSETS[name], file)
    return paths


def prepared(name, manifest=None) -> Optional[str]:
    """Path of a prepared asset, or None if it has not been prepared yet."""
    try:
        return str(resolve(manifest, names=(name,))[name])
    except (FileNotFoundError, KeyError):
        return None


def is_published(path) -> bool:
    """True if the file's SHA-256 equals that of a published checkpoint or tokenizer."""
    digest = sha256_file(path)
    return any(ASSETS[name].sha256 == digest for name in ("checkpoint", "tokenizer"))


def orders_for(steps: int, paths: dict) -> Path:
    key = {20: "orders", 32: "orders_32"}.get(steps)
    if key is None:
        raise ValueError("Prepared orders cover the released 20- and 32-step schedules")
    return paths[key]
