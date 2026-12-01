"""Download exact public Whisper encoder tensors, without its decoder."""

from pathlib import Path
import argparse
import concurrent.futures as cf
from http.client import HTTPException
import json
import os
import re
import struct
import tempfile
import urllib.parse
import urllib.request


REVISION = "06f233fe06e710322aca913c1bc4249a0d71fce1"
BASE = f"https://huggingface.co/openai/whisper-large-v3/resolve/{REVISION}/"
MODEL_URL = BASE + "model.safetensors"
RANGE_PATTERN = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
CHUNK_BYTES = 16 * 1024 * 1024
TIMEOUT = 120


def publish_file(temporary, destination):
    """Atomically publish a staged file without replacing an existing path."""
    if os.name == "nt":
        temporary.rename(destination)
    else:
        os.link(temporary, destination)
        temporary.unlink()


def uncached_hf_range_url(url, first, last):
    """Give a pinned HF Resolve request a cache key specific to its byte range."""
    parts = urllib.parse.urlsplit(url)
    if (parts.scheme != "https" or parts.netloc != "huggingface.co"
            or not re.match(r"/[^/]+/[^/]+/resolve/[0-9a-f]{40}/", parts.path)):
        return url
    separator = "&" if parts.query else ""
    query = f"{parts.query}{separator}flag2027_range={first}-{last}"
    return urllib.parse.urlunsplit(parts._replace(query=query))


def request_bytes(opener, url, first=None, last=None):
    headers = {"Accept-Encoding": "identity"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"
    for attempt in range(3):
        target = uncached_hf_range_url(url, first, last) if attempt and first is not None else url
        request = urllib.request.Request(target, headers=headers)
        try:
            with opener.open(request, timeout=TIMEOUT) as response:
                if first is None:
                    return response.read()
                match = RANGE_PATTERN.fullmatch(response.headers.get("Content-Range", ""))
                if (response.status != 206 or not match
                        or tuple(map(int, match.groups()[:2])) != (first, last)
                        or int(match.group(3)) <= last):
                    raise ValueError(f"Public endpoint did not honor exact tensor byte range {first}-{last}")
                length = last - first + 1
                data = response.read(length + 1)
                if len(data) != length:
                    raise ValueError(f"Incomplete or oversized tensor byte range {first}-{last}")
                return data
        except (OSError, ValueError, HTTPException):
            if attempt == 2:
                raise


def download_encoder(out, workers=6, *, output_file=None, opener=None, standalone=True,
                     model_url=MODEL_URL, parts_dir=None):
    """Write the exact encoder-only safetensors and return its provenance receipt.

    The legacy command owns ancillary files. The unified downloader provides a
    staging path for the tensor and verifies it before publication.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    output = Path(output_file) if output_file is not None else out / "encoder.safetensors"
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if opener is None:
        opener = urllib.request.build_opener()
    if standalone:
        for name in ("config.json", "preprocessor_config.json", "README.md"):
            path = out / name
            if not path.exists():
                data = request_bytes(opener, BASE + name)
                with path.open("xb") as stream:
                    stream.write(data)

    header_length = struct.unpack("<Q", request_bytes(opener, model_url, 0, 7))[0]
    if not 1 <= header_length <= 100_000_000:
        raise ValueError("Unexpected safetensors header size")
    header = json.loads(request_bytes(opener, model_url, 8, header_length + 7))
    tensors = {key.removeprefix("model.encoder."): dict(value) for key, value in header.items()
               if key.startswith("model.encoder.")}
    if len(tensors) <= 400:
        raise ValueError("Unexpected public encoder tensor set")
    ranges = sorted(tuple(value["data_offsets"]) for value in tensors.values())
    lo, hi = ranges[0][0], ranges[-1][1]
    if (any(not 0 <= start <= end for start, end in ranges)
            or any(left[1] != right[0] for left, right in zip(ranges, ranges[1:]))):
        raise ValueError("Encoder tensors are not contiguous")
    for value in tensors.values():
        value["data_offsets"] = [offset - lo for offset in value["data_offsets"]]
    tensor_count = len(tensors)
    tensors["__metadata__"] = {
        "format": "pt", "source_repository": "openai/whisper-large-v3", "source_revision": REVISION,
        "selection": "model.encoder.* only, names prefix removed",
    }
    encoded = json.dumps(tensors, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    parts = Path(parts_dir) if parts_dir is not None else out / "parts"
    if parts.is_symlink():
        raise ValueError(f"Invalid Whisper chunk directory: {parts}")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(index, start, min(hi, start + CHUNK_BYTES))
            for index, start in enumerate(range(lo, hi, CHUNK_BYTES))]

    def part(job):
        index, start, end = job
        path = parts / f"{index:04d}.bin"
        if path.is_symlink():
            raise ValueError(f"Invalid Whisper chunk: {path}")
        if path.exists():
            if path.is_file() and path.stat().st_size == end - start:
                return path
            if standalone or not path.is_file():
                raise ValueError(f"Existing incomplete range part: {path}")
            path.unlink()
        data = request_bytes(opener, model_url, 8 + header_length + start, 8 + header_length + end - 1)
        # A killed writer can only strand a temporary file. The resumable
        # chunk name becomes visible after all bytes are written.
        with tempfile.NamedTemporaryFile(dir=parts, prefix=f".{index:04d}-", suffix=".part",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        try:
            publish_file(temporary, path)
        except FileExistsError:
            if not path.is_file() or path.stat().st_size != end - start:
                raise
        finally:
            temporary.unlink(missing_ok=True)
        if standalone:
            print(json.dumps({"chunk": index, "bytes": len(data)}), flush=True)
        return path

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(part, jobs))
    with output.open("xb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        for path in chunks:
            stream.write(path.read_bytes())

    receipt = {
        "repository": "openai/whisper-large-v3", "revision": REVISION, "encoder_tensors": tensor_count,
        "encoder_data_bytes": hi - lo, "encoder_only": True, "decoder_downloaded": False,
        "exact_public_tensor_bytes": True,
        "source_range": [8 + header_length + lo, 8 + header_length + hi - 1],
    }
    if standalone:
        (out / "DOWNLOAD_READY.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt))
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    download_encoder(args.output, workers=args.workers)


if __name__ == "__main__":
    main()
