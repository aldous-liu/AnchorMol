#!/usr/bin/env python3
"""Download or unpack the AnchorMol v1.0 carry-10 assets safely.

The 10 weight checkpoints and 25 fold anchors are published as GitHub Release
v1.0.0 attachments (``anchormol_v1.0_carry10_assets.tar.gz`` and its
``anchormol_v1.0_carry10_assets.sha256`` sidecar; kept outside git because the
archive exceeds 500 MB).

Running ``python scripts/download_weights.py`` with no arguments automatically:
  1. Resolves the GitHub Release attachment URL from the local
     ``git remote origin`` URL (or ``--repo`` / ``ANCHORMOL_GITHUB_REPO``).
  2. Reads the trusted SHA-256 digests from local ``RELEASE_ARCHIVE.json``
     (never trusting the downloaded archive alone).
  3. Downloads the ``.tar.gz`` archive and verifies the ``.sha256`` sidecar
     and archive SHA-256 (plus exact byte size when pinned).
  4. Unpacks into a temporary directory, verifies every member byte-for-byte
     against ``ARTIFACTS_MANIFEST.json``, and atomically activates the target
     assets directory with rollback on failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import PurePosixPath

ROOT = (
    Path(__file__).resolve().parents[1]
    if (Path(__file__).resolve().parents[1] / "RELEASE_ARCHIVE.json").exists()
    else Path.cwd()
)
ARCHIVE_NAME = "anchormol_v1.0_carry10_assets.tar.gz"
SIDECAR_NAME = "anchormol_v1.0_carry10_assets.sha256"
DEFAULT_RELEASE_TAG = "v1.0.0"
GITHUB_REPO_ENV = "ANCHORMOL_GITHUB_REPO"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _release_archive() -> dict:
    for candidate in (ROOT / "RELEASE_ARCHIVE.json", Path.cwd() / "RELEASE_ARCHIVE.json"):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


def _parse_github_repo(remote_url: str) -> str | None:
    text = (remote_url or "").strip()
    if not text:
        return None
    m = re.match(r"^(?:https?://github\.com/|git@github\.com:|ssh://git@github\.com/)([^/]+/[^/]+?)(?:\.git)?/?$", text)
    if m:
        return m.group(1)
    if re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", text):
        return text
    return None


def _detect_github_repo(explicit_repo: str | None, release: dict) -> str | None:
    for candidate in (
        explicit_repo,
        os.environ.get(GITHUB_REPO_ENV),
        release.get("github_repo"),
    ):
        parsed = _parse_github_repo(str(candidate or ""))
        if parsed and not parsed.upper().startswith("OWNER/"):
            return parsed
    try:
        proc = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0:
            parsed = _parse_github_repo(proc.stdout.strip())
            if parsed:
                return parsed
    except Exception:
        pass
    return None


def _github_release_urls(repo: str, tag: str, archive_name: str, sidecar_name: str) -> tuple[str, str]:
    base = f"https://github.com/{repo}/releases/download/{tag}"
    return f"{base}/{archive_name}", f"{base}/{sidecar_name}"


def _download_file(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "AnchorMol-downloader/1.0.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)


def _verify_sidecar_file(sidecar: Path, expected_archive_sha: str, expected_archive_name: str) -> None:
    parts = sidecar.read_text(encoding="utf-8").strip().split()
    if not parts:
        raise SystemExit(f"sidecar checksum file is empty: {sidecar}")
    got_sha = parts[0].lower()
    if got_sha != expected_archive_sha.lower():
        raise SystemExit(
            f"sidecar sha256 disagrees with trusted RELEASE_ARCHIVE.json: {got_sha} != {expected_archive_sha}"
        )
    if len(parts) >= 2 and Path(parts[1]).name != expected_archive_name:
        raise SystemExit(
            f"sidecar filename mismatch: {parts[1]} != {expected_archive_name}"
        )


def _trusted_digest(archive: Path, explicit: str | None) -> tuple[str | None, str | None]:
    """Return (archive_sha256, manifest_sha256) from trusted local metadata."""
    release = _release_archive()
    archive_sha = explicit or release.get("archive_sha256")
    manifest_sha = release.get("manifest_sha256")
    if archive_sha is None:
        for sidecar in (
            archive.with_name(archive.name + ".sha256"),
            archive.with_name(SIDECAR_NAME),
        ):
            if sidecar.exists():
                first = sidecar.read_text(encoding="utf-8").strip().split()
                archive_sha = first[0] if first else None
                if archive_sha:
                    break
    return archive_sha, manifest_sha


def _safe_members(tar: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    """Validate member names and types against the resolved destination root."""
    root = Path(dest).expanduser().resolve()
    members = []
    for member in tar.getmembers():
        if member.isdir():
            continue
        if not member.isfile():
            raise SystemExit(f"unsafe archive member type (only regular files/dirs): {member.name}")
        rel = PurePosixPath(member.name)
        if rel.is_absolute() or any(part in ("..", "") for part in rel.parts):
            raise SystemExit(f"unsafe archive member path: {member.name}")
        target = (root / Path(*rel.parts)).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            raise SystemExit(f"archive member escapes destination: {member.name}")
        if target == root:
            raise SystemExit(f"archive member resolves to destination root: {member.name}")
        members.append(member)
    if not members:
        raise SystemExit("archive contains no files")
    return members


def _extract(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        members = _safe_members(tar, dest)
        for member in members:
            target = dest / PurePosixPath(member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise SystemExit(f"cannot read archive member: {member.name}")
            with open(target, "wb") as out:
                shutil.copyfileobj(source, out)


def _flatten(root: Path) -> Path:
    entries = [p for p in root.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]
    return root


def _activate(prepared: Path, assets_dir: Path) -> None:
    """Atomic same-volume switch: stage -> backup old -> replace; rollback on error.

    Never deletes old files one by one: if the final switch raises, the old
    directory is restored untouched.
    """
    prepared = Path(prepared).expanduser().resolve()
    assets_dir = Path(assets_dir).expanduser().resolve()
    parent = assets_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    stage = parent / (assets_dir.name + ".stage")
    backup = parent / (assets_dir.name + ".bak")
    for tmp in (stage, backup):
        if tmp.exists():
            shutil.rmtree(tmp)
    shutil.move(str(prepared), str(stage))
    had_old = assets_dir.exists()
    try:
        if had_old:
            os.replace(assets_dir, backup)
        os.replace(stage, assets_dir)
    except BaseException:
        if had_old and backup.exists() and not assets_dir.exists():
            os.replace(backup, assets_dir)
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", default="assets", help="target assets directory (default: ./assets)")
    parser.add_argument("--local-archive", help="existing tar.gz to unpack offline")
    parser.add_argument("--url", help="override archive download URL (default: auto GitHub Release attachment)")
    parser.add_argument("--repo", help="GitHub repository org/repo (default: git remote origin)")
    parser.add_argument("--tag", help="GitHub Release tag (default: RELEASE_ARCHIVE.json release_tag or v1.0.0)")
    parser.add_argument("--sha256", help="override trusted archive SHA-256 (default: RELEASE_ARCHIVE.json)")
    parser.add_argument("--check", action="store_true", help="verify an existing assets directory")
    args = parser.parse_args(argv)

    from anchormol.assets import verify_manifest

    assets_dir = Path(args.assets).expanduser().resolve()
    if args.check:
        report = verify_manifest(assets_dir, require_complete=True)
        print(json.dumps(report, indent=2))
        return 0

    release = _release_archive()
    archive_name = str(release.get("archive_name") or ARCHIVE_NAME)
    sidecar_name = str(release.get("sidecar_name") or SIDECAR_NAME)
    release_tag = str(args.tag or release.get("release_tag") or DEFAULT_RELEASE_TAG)

    workdir = Path(tempfile.mkdtemp(prefix="anchormol_assets_"))
    try:
        sidecar_downloaded: Path | None = None
        if args.local_archive:
            archive = Path(args.local_archive).expanduser().resolve()
            if not archive.is_file():
                raise SystemExit(f"local archive not found: {archive}")
        else:
            if args.url:
                archive_url = args.url
                sidecar_url = None
            else:
                repo = _detect_github_repo(args.repo, release)
                if not repo:
                    raise SystemExit(
                        "cannot determine GitHub repository for automatic Release download: "
                        "clone from GitHub (git remote origin), pass --repo org/repo "
                        "(or set ANCHORMOL_GITHUB_REPO), or pass --local-archive /path/to/" + archive_name
                    )
                archive_url, sidecar_url = _github_release_urls(repo, release_tag, archive_name, sidecar_name)

            archive_sha_pre, _ = _trusted_digest(workdir / archive_name, args.sha256)
            if not archive_sha_pre:
                raise SystemExit(
                    "refusing to download without a trusted SHA-256 in RELEASE_ARCHIVE.json or --sha256"
                )
            if sidecar_url:
                sidecar_path = workdir / sidecar_name
                try:
                    _download_file(sidecar_url, sidecar_path)
                    _verify_sidecar_file(sidecar_path, archive_sha_pre, archive_name)
                    sidecar_downloaded = sidecar_path
                except urllib.error.HTTPError as exc:
                    if exc.code != 404:
                        raise SystemExit(f"failed to download sidecar {sidecar_url}: {exc}")
            archive = workdir / archive_name
            _download_file(archive_url, archive)

        archive_sha, manifest_sha = _trusted_digest(archive, args.sha256)
        if not archive_sha:
            raise SystemExit(
                "refusing to extract: no trusted SHA-256 (pass --sha256 or place "
                f"{sidecar_name} / RELEASE_ARCHIVE.json beside it)"
            )
        expected_bytes = release.get("archive_bytes") if not args.sha256 else None
        if expected_bytes is not None and archive.stat().st_size != int(expected_bytes):
            raise SystemExit(
                f"archive byte count mismatch: {archive.stat().st_size} != {int(expected_bytes)}"
            )
        actual = sha256_file(archive)
        if actual != archive_sha:
            raise SystemExit(f"archive sha256 mismatch: {actual} != {archive_sha}")

        extract_dir = workdir / "unpacked"
        extract_dir.mkdir()
        _extract(archive, extract_dir)
        prepared = _flatten(extract_dir)
        manifest_path = prepared / "meta" / "ARTIFACTS_MANIFEST.json"
        if not manifest_path.exists():
            raise SystemExit("archive does not contain meta/ARTIFACTS_MANIFEST.json")
        if manifest_sha:
            got = sha256_file(manifest_path)
            if got != manifest_sha:
                raise SystemExit(f"manifest sha256 mismatch: {got} != {manifest_sha}")
        report = verify_manifest(prepared, require_complete=True)
        _activate(prepared, assets_dir)
        summary = {"activated": str(assets_dir), **report}
        if sidecar_downloaded is not None:
            summary["sidecar_verified"] = True
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
