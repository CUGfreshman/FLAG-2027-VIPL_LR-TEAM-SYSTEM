#!/usr/bin/env python3
"""Download or verify the pinned encoder artifacts used by the released system."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from download_whisper_encoder import download_encoder, publish_file, uncached_hf_range_url

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "weights_manifest.json"
ENCODERS = ("peav", "facenet", "wespeaker", "imagebind", "arcface", "dinov2", "whisper13", "sources")
CHUNK_SIZE = 1024 * 1024
ATTEMPTS = 3
TIMEOUT = 120
SHA256 = re.compile(r"[0-9a-f]{64}")
CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
SOURCES = (
    ("imagebind", "https://github.com/facebookresearch/ImageBind.git",
     "53680b02d7e37b19b124fa37bae4b6c98c38f5be"),
    ("insightface", "https://github.com/deepinsight/insightface.git",
     "c6c3af7bd2d0a0bf4b78c78437357f3521aa5d52"),
)
ARCFACE_MEMBERS = {"det_10g.onnx", "w600k_r50.onnx"}
WHISPER_ENCODER = "whisper-large-v3-encoder/encoder.safetensors"


@dataclass(frozen=True)
class Artifact:
    encoder: str
    path: str
    url: str
    size: int
    sha256: str | None
    archive_member: str | None = None


class DownloadError(ValueError):
    """The download or its pinned artifact failed validation."""


def load_manifest(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    # Only the transport archive may lack a digest. The two published ONNX
    # members are always verified against their authoritative digests.
    def parse(row, archive=False):
        entry = Artifact(**{key: row[key] for key in ("encoder", "path", "url", "size", "sha256")},
                         archive_member=row.get("archive_member"))
        if (entry.encoder not in ENCODERS[:-1] or type(entry.size) is not int
                or entry.size < 1
                or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", entry.path)
                or any(part in (".", "..") for part in entry.path.split("/"))
                or (not archive and entry.sha256 is None)
                or (entry.sha256 is not None and not SHA256.fullmatch(entry.sha256))
                or (entry.archive_member is not None and
                    (entry.encoder != "arcface" or entry.archive_member not in ARCFACE_MEMBERS))):
            raise DownloadError(f"Invalid manifest entry: {entry}")
        return entry

    files = [parse(row) for row in value["files"]]
    archives = [parse(row, archive=True) for row in value.get("archives", [])]
    paths = [entry.path for entry in files + archives]
    if len(set(paths)) != len(paths):
        raise DownloadError("Duplicate artifact paths in weights manifest")
    if any(entry.encoder != "arcface" for entry in archives) or len(archives) > 1:
        raise DownloadError("Weights manifest must contain at most one ArcFace transport archive")
    members = [entry.archive_member for entry in files if entry.archive_member is not None]
    if (archives or members) and (len(archives) != 1 or sorted(members) != sorted(ARCFACE_MEMBERS)):
        raise DownloadError("The ArcFace transport archive must specify exactly the two ONNX members")
    return files, archives


def target_path(root, relative):
    path = root / relative
    # The selected root may itself be a symlink. Paths below it are controlled
    # by the manifest and must stay inside that root.
    if not path.resolve().is_relative_to(root) or path.is_symlink():
        raise DownloadError(f"Artifact path crosses a symbolic link: {path}")
    return path


def check_file(path, artifact, *, follow_symlinks=False):
    if (not follow_symlinks and path.is_symlink()) or (path.exists() and not path.is_file()):
        return "INVALID", "expected a regular file"
    if not path.exists():
        return "MISSING", "file does not exist"
    size = path.stat().st_size
    if size != artifact.size:
        return "INVALID", f"size {size:,} bytes, expected {artifact.size:,}"
    if artifact.sha256 is not None:
        checksum = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(CHUNK_SIZE), b""):
                checksum.update(block)
        digest = checksum.hexdigest()
        if digest != artifact.sha256:
            return "INVALID", f"SHA-256 mismatch (got {digest}, expected {artifact.sha256})"
    return "OK", f"{size:,}/{artifact.size:,} bytes"


def reusable(path, artifact, action="SKIP"):
    status, detail = check_file(path, artifact)
    if status == "OK":
        print(f"{action} {path} {detail}", flush=True)
        return True
    if status == "INVALID":
        raise DownloadError(f"Existing file {path}: {detail}. Move it aside before retrying.")
    return False


@contextmanager
def lock_root(root):
    """Serialize mutations of a destination root, including its resumable files."""
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".download_weights.lock"
    if lock_path.is_symlink() or (lock_path.exists() and not lock_path.is_file()):
        raise DownloadError(f"Invalid download lock: {lock_path}")
    with lock_path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise DownloadError(f"Could not lock {root}: {exc}. Check for another download in progress.") from exc
        yield


def publish(temporary, destination, artifact, *, checked=None):
    status, detail = checked if checked is not None else check_file(temporary, artifact)
    if status != "OK":
        # The temporary filename belongs to this download. An invalid final
        # path, if present, is handled separately and is never replaced.
        temporary.unlink()
        raise DownloadError(f"Validation failed for {destination}: {detail}")
    try:
        publish_file(temporary, destination)
    except FileExistsError:
        if not reusable(destination, artifact):
            raise DownloadError(f"Destination changed during publication: {destination}")
        temporary.unlink()
        return False
    except OSError as exc:
        raise DownloadError(f"Could not publish {destination} atomically: {exc}") from exc
    print(f"OK {destination} {detail}", flush=True)
    return True


def part_path(destination):
    partial = destination.with_name(destination.name + ".part")
    if partial.is_symlink() or (partial.exists() and not partial.is_file()):
        raise DownloadError(f"Invalid partial path: {partial}")
    return partial


def fetch_once(artifact, partial, opener, *, retry=False):
    offset = partial.stat().st_size if partial.exists() else 0
    if offset == artifact.size:
        return
    if offset > artifact.size:
        raise DownloadError(f"{artifact.path}: partial file exceeds its pinned size")
    headers = {"Accept-Encoding": "identity"}
    url = artifact.url
    if offset:
        headers["Range"] = f"bytes={offset}-"
        if retry:
            url = uncached_hf_range_url(url, offset, artifact.size - 1)
    request = urllib.request.Request(url, headers=headers)
    with opener.open(request, timeout=TIMEOUT) as response:
        if offset:
            match = CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if response.status != 206 or not match or tuple(map(int, match.groups())) != (
                    offset, artifact.size - 1, artifact.size):
                raise DownloadError(f"{artifact.path}: server did not honor the exact resume range "
                                    f"bytes={offset}-{artifact.size - 1}")
        elif response.status != 200:
            raise DownloadError(f"{artifact.path}: expected HTTP 200, got {response.status}")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != artifact.size - offset:
            raise DownloadError(f"{artifact.path}: response size {length}, expected {artifact.size - offset}")
        count = offset
        with partial.open("ab") as destination:
            while (block := response.read(CHUNK_SIZE)):
                if count + len(block) > artifact.size:
                    raise DownloadError(f"{artifact.path}: response exceeded its pinned size")
                destination.write(block)
                count += len(block)
        if count != artifact.size:
            raise DownloadError(f"{artifact.path}: received {count:,}/{artifact.size:,} bytes")


def download(artifact, destination, opener):
    if reusable(destination, artifact):
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = part_path(destination)
    for attempt in range(1, ATTEMPTS + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            fetch_once(artifact, partial, opener, retry=attempt > 1)
            return publish(partial, destination, artifact)
        except (OSError, ValueError, HTTPException) as exc:
            if attempt == ATTEMPTS:
                raise DownloadError(f"{destination}: failed after {ATTEMPTS} attempts: {exc}") from exc
            print(f"RETRY {attempt}/{ATTEMPTS} {destination} "
                  f"{offset:,}/{artifact.size:,} bytes ({exc})", file=sys.stderr, flush=True)


def clean_whisper_parts(parts):
    if not parts.is_dir() or parts.is_symlink():
        return
    for chunk in parts.iterdir():
        if (re.fullmatch(r"(?:\d{4}\.bin|\.\d{4}-[A-Za-z0-9_-]+\.part)", chunk.name)
                and chunk.is_file() and not chunk.is_symlink()):
            chunk.unlink()
    if not any(parts.iterdir()):
        parts.rmdir()
        if not any(parts.parent.iterdir()):
            parts.parent.rmdir()


def download_whisper(artifact, destination, opener):
    parts_root = destination.parent / "parts"
    if parts_root.is_symlink():
        raise DownloadError(f"Invalid Whisper chunk directory: {parts_root}")
    parts = parts_root / "download_weights"
    if reusable(destination, artifact):
        clean_whisper_parts(parts)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = part_path(destination)
    # The range chunks are resumable. A partial assembly can be rebuilt from
    # those chunks, and is never treated as a completed encoder.
    if temporary.exists():
        status, _ = check_file(temporary, artifact)
        if status != "OK":
            temporary.unlink()
    if not temporary.exists():
        download_encoder(destination.parent, output_file=temporary, opener=opener,
                         standalone=False, model_url=artifact.url, parts_dir=parts)
    try:
        publish(temporary, destination, artifact)
    finally:
        # An assembled file that failed integrity checking needs fresh ranges
        # on retry. The standalone CLI has its own independently kept cache.
        clean_whisper_parts(parts)


def unpack_arcface(archive, entries, weights, opener):
    needed = [(entry, target_path(weights, entry.path)) for entry in entries]
    needed = [(entry, path) for entry, path in needed if not reusable(path, entry)]
    if not needed:
        return
    archive_path = target_path(weights, archive.path)
    if archive_path.exists():
        # Preserve an archive supplied by the caller, even after a successful
        # extraction. Only archives owned by this invocation are deleted.
        if not reusable(archive_path, archive):
            raise DownloadError(f"Archive is unavailable: {archive_path}")
        zip_target = archive_path
        owned_archive = False
    else:
        owned_archive = download(archive, archive_path, opener)
        zip_target = archive_path
    staged = []
    try:
        with zipfile.ZipFile(zip_target) as container:
            for entry, destination in needed:
                matches = [item for item in container.infolist() if item.filename == entry.archive_member]
                if len(matches) != 1 or matches[0].file_size != entry.size:
                    raise DownloadError(f"{archive_path}: invalid ZIP member {entry.archive_member}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".onnx-", delete=False) as output:
                    temporary = Path(output.name)
                    staged.append((temporary, destination, entry))
                    count = 0
                    with container.open(matches[0]) as source:
                        while (block := source.read(CHUNK_SIZE)):
                            count += len(block)
                            if count > entry.size:
                                raise DownloadError(f"{destination}: ZIP member exceeds pinned size")
                            output.write(block)
                status, reason = check_file(temporary, entry)
                if status != "OK":
                    raise DownloadError(f"{destination}: ZIP member failed verification: {reason}")
        for temporary, destination, entry in staged:
            publish(temporary, destination, entry, checked=("OK", f"{entry.size:,}/{entry.size:,} bytes"))
    finally:
        for temporary, _, _ in staged:
            temporary.unlink(missing_ok=True)
        if owned_archive:
            archive_path.unlink(missing_ok=True)


def check_source(path, commit):
    if not path.exists() and not path.is_symlink():
        return "MISSING", "source checkout does not exist"
    if path.is_symlink() or not (path / ".git").is_dir():
        return "INVALID", "expected an independent Git checkout"
    try:
        actual = subprocess.check_output(
            ["git", "-c", "core.longpaths=true", "-C", str(path), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.STDOUT, timeout=TIMEOUT).strip()
        clean = not subprocess.check_output(
            ["git", "-c", "core.longpaths=true", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True,
            stderr=subprocess.STDOUT, timeout=TIMEOUT).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return "INVALID", str(exc)
    if actual != commit:
        return "INVALID", f"commit {actual}, expected {commit}"
    if not clean:
        return "INVALID", "tracked source files have local changes"
    return "OK", commit


def download_source(path, url, commit):
    status, detail = check_source(path, commit)
    if status == "OK":
        print(f"SKIP {path} {detail}", flush=True)
        return
    if status == "INVALID":
        raise DownloadError(f"Existing source {path}: {detail}. Move it aside before retrying.")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with tempfile.TemporaryDirectory(dir=path.parent, prefix=".source-") as temporary:
                checkout = Path(temporary) / path.name
                git = ["git", "-c", "core.longpaths=true", "-c", "advice.detachedHead=false"]
                subprocess.run([*git, "clone", "--quiet", "--no-checkout", url, str(checkout)],
                               check=True, stdin=subprocess.DEVNULL, timeout=600)
                subprocess.run([*git, "-C", str(checkout), "checkout", "--detach", "--quiet", commit],
                               check=True, stdin=subprocess.DEVNULL, timeout=TIMEOUT)
                status, detail = check_source(checkout, commit)
                if status != "OK":
                    raise DownloadError(f"Source checkout {path}: {detail}")
                if path.exists() or path.is_symlink():
                    raise DownloadError(f"Destination appeared during clone: {path}")
                checkout.rename(path)
            print(f"OK {path} {commit}", flush=True)
            return
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if attempt == ATTEMPTS or path.exists() or path.is_symlink():
                raise DownloadError(f"{path}: source checkout failed: {exc}") from exc
            print(f"RETRY {attempt}/{ATTEMPTS} {path} ({exc})", file=sys.stderr, flush=True)


def main(argv=None, *, manifest_path=MANIFEST):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=ENCODERS, help="download only the named groups")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights",
                        help="destination for weights (default: weights/ in this repository)")
    parser.add_argument("--external-dir", type=Path, default=ROOT / "external",
                        help="destination for source checkouts (default: external/ in this repository)")
    parser.add_argument("--no-sources", action="store_true", help="skip both source checkouts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="list the selected artifacts without accessing the network")
    mode.add_argument("--verify-only", action="store_true", help="check selected local artifacts without downloading")
    args = parser.parse_args(argv)
    selected = set(args.only or ENCODERS)
    if args.no_sources:
        selected.discard("sources")
    weights = args.weights_dir.resolve()
    external = args.external_dir.resolve()
    try:
        all_files, all_archives = load_manifest(manifest_path)
        files = [entry for entry in all_files if entry.encoder in selected]
        archives = [entry for entry in all_archives if entry.encoder in selected]
        sources = SOURCES if "sources" in selected else ()
        if args.dry_run:
            for entry in archives + files:
                label = f" (ZIP member {entry.archive_member})" if entry.archive_member else ""
                if entry.path == WHISPER_ENCODER:
                    label = " (Whisper encoder ranges only)"
                print(f"{entry.encoder} {target_path(weights, entry.path)} "
                      f"{entry.size:,} bytes{label} {entry.url}")
            for name, url, revision in sources:
                print(f"sources {target_path(external, name)} Git checkout at {revision} (size varies) {url}")
            return 0
        if args.verify_only:
            good = True
            for entry in files:
                path = weights / entry.path
                status, reason = check_file(path, entry, follow_symlinks=True)
                print(f"{status} {path}: {reason}")
                good &= status == "OK"
            for name, _, revision in sources:
                path = target_path(external, name)
                status, reason = check_source(path, revision)
                print(f"{status} {path}: {reason}")
                good &= status == "OK"
            return 0 if good else 1

        opener = urllib.request.build_opener()
        with ExitStack() as locks:
            roots = ({weights} if files else set()) | ({external} if sources else set())
            for root in sorted(roots):
                locks.enter_context(lock_root(root))
            for entry in files:
                if entry.archive_member:
                    continue
                path = target_path(weights, entry.path)
                if entry.path == WHISPER_ENCODER:
                    download_whisper(entry, path, opener)
                else:
                    download(entry, path, opener)
            if archives:
                unpack_arcface(archives[0], [entry for entry in files if entry.archive_member], weights, opener)
            for name, url, revision in sources:
                download_source(target_path(external, name), url, revision)
    except (OSError, ValueError, KeyError, TypeError, HTTPException, zipfile.BadZipFile) as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
