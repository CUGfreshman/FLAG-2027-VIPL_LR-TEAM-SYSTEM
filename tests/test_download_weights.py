"""Offline exercises for the public weight downloader."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import struct
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
import urllib.parse
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_weights
from download_whisper_encoder import request_bytes


class ArtifactServer(BaseHTTPRequestHandler):
    def do_GET(self):
        requested = self.headers.get("Range")
        self.server.requests.append((self.path, requested))
        path = urllib.parse.urlsplit(self.path)
        if path.path not in self.server.payloads:
            self.send_error(404)
            return
        data = self.server.payloads[path.path]
        if requested:
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
            if not match:
                self.send_error(416)
                return
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else len(data) - 1
            if path.path in self.server.stale_ranges and "flag2027_range=" not in path.query:
                start, end = 0, 3
            if not 0 <= start <= end < len(data):
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            data = data[start:end + 1]
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass


class DownloadWeightsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.weights = self.root / "encoder weights"
        self.manifest = self.root / "weights_manifest.json"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), ArtifactServer)
        self.server.requests = []
        self.server.payloads = {}
        self.server.stale_ranges = set()
        worker = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(self.server.shutdown)

    def file_record(self, filename, payload, encoder="facenet", **fields):
        path = fields.pop("http_path", "/" + filename)
        self.server.payloads[path] = payload
        return {"encoder": encoder, "path": filename, "url": f"http://127.0.0.1:{self.server.server_port}{path}",
                "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                "sha256_source": "synthetic", **fields}

    def run_cli(self, files, *args, archives=()):
        self.manifest.write_text(json.dumps({"files": files, "archives": list(archives)}), encoding="utf-8")
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(out):
            result = download_weights.main(["--weights-dir", str(self.weights),
                "--external-dir", str(self.root / "source checkouts"), "--no-sources", *args],
                manifest_path=self.manifest)
        return result, out.getvalue(), err.getvalue()

    def write_local(self, filename, payload):
        path = self.weights / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return path

    def test_download_and_verify(self):
        payload = b"checkpoint" * 410
        record = self.file_record("facenet/weights.bin", payload)
        rc, out, err = self.run_cli([record], "--only", "facenet")
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("4,100/4,100 bytes", out)
        self.assertEqual((self.weights / record["path"]).read_bytes(), payload)
        self.assertFalse((self.weights / (record["path"] + ".part")).exists())

    def test_resume_part(self):
        payload = bytes(range(256)) * 16
        record = self.file_record("facenet/resume.bin", payload)
        partial = self.write_local(record["path"] + ".part", payload[:1027])
        self.assertEqual(self.run_cli([record])[0], 0)
        self.assertEqual(self.server.requests, [("/" + record["path"], "bytes=1027-")])
        self.assertEqual((self.weights / record["path"]).read_bytes(), payload)
        self.assertFalse(partial.exists())

    def local_hf_opener(self):
        """Route pinned Hugging Face URLs to the offline test server."""
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        class LocalOpener:
            def open(_, request, timeout):
                path = urllib.parse.urlsplit(request.full_url)
                if (path.scheme, path.netloc) != ("https", "huggingface.co"):
                    raise AssertionError(f"Unexpected URL: {request.full_url}")
                address = f"http://127.0.0.1:{self.server.server_port}"
                target = urllib.parse.urlunsplit(path._replace(scheme="", netloc=""))
                local = urllib.request.Request(address + target, headers=dict(request.header_items()))
                return opener.open(local, timeout=timeout)

        return LocalOpener()

    def test_stale_hf_resume_retries_with_range_specific_url(self):
        payload = bytes(range(256)) * 16
        path = "/owner/model/resolve/" + "a" * 40 + "/weights.bin"
        url = "https://huggingface.co" + path
        record = self.file_record("facenet/fresh.bin", payload, http_path=path, url=url)
        self.server.stale_ranges.add(path)
        partial = self.write_local(record["path"] + ".part", payload[:1027])
        with patch.object(download_weights.urllib.request, "build_opener", return_value=self.local_hf_opener()):
            rc, _, err = self.run_cli([record])
        self.assertEqual(rc, 0)
        self.assertIn("did not honor the exact resume range", err)
        self.assertEqual(self.server.requests, [(path, "bytes=1027-"),
            (path + "?flag2027_range=1027-4095", "bytes=1027-")])
        self.assertEqual((self.weights / record["path"]).read_bytes(), payload)
        self.assertFalse(partial.exists())

    def test_stale_whisper_range_retries_with_range_specific_url(self):
        path = "/openai/model/resolve/" + "b" * 40 + "/model.safetensors"
        url = "https://huggingface.co" + path + "?download=true"
        payload = bytes(range(25))
        self.server.payloads[path] = payload
        self.server.stale_ranges.add(path)
        self.assertEqual(request_bytes(self.local_hf_opener(), url, 10, 14), payload[10:15])
        self.assertEqual(self.server.requests, [(path + "?download=true", "bytes=10-14"),
            (path + "?download=true&flag2027_range=10-14", "bytes=10-14")])

    def test_sha256_mismatch_leaves_no_final_file(self):
        record = self.file_record("facenet/corrupt.bin", b"corrupt" * 300, sha256="0" * 64)
        rc, _, err = self.run_cli([record])
        self.assertEqual(rc, 1)
        self.assertIn("SHA-256 mismatch", err)
        self.assertEqual(len(self.server.requests), 3)
        self.assertFalse((self.weights / record["path"]).exists())

    def test_valid_existing_file_is_skipped(self):
        payload = b"already here" * 200
        record = self.file_record("facenet/already.bin", payload)
        path = self.write_local(record["path"], payload)
        before = path.stat().st_mtime_ns
        rc, out, err = self.run_cli([record])
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("SKIP", out)
        self.assertEqual(path.stat().st_mtime_ns, before)
        self.assertFalse(self.server.requests)

    def test_existing_invalid_final_is_preserved(self):
        record = self.file_record("facenet/existing.bin", b"public")
        path = self.write_local(record["path"], b"custom")
        rc, _, err = self.run_cli([record])
        self.assertEqual(rc, 1)
        self.assertIn("Existing file", err)
        self.assertEqual(path.read_bytes(), b"custom")
        self.assertFalse(self.server.requests)

    def test_only_filters_multiple_groups(self):
        a = self.file_record("facenet/one.bin", b"aa" * 1024)
        b = self.file_record("wespeaker/two.bin", b"bb" * 1024, "wespeaker")
        c = self.file_record("imagebind/three.bin", b"cc" * 1024, "imagebind")
        self.assertEqual(self.run_cli([a, b, c], "--only", "facenet", "wespeaker")[0], 0)
        self.assertEqual({path for path, _ in self.server.requests}, {"/" + a["path"], "/" + b["path"]})
        self.assertFalse((self.weights / c["path"]).exists())

    def test_dry_run_performs_no_network_access(self):
        record = self.file_record("facenet/listed.bin", b"dry run" * 300)
        with patch.object(download_weights.urllib.request, "build_opener", side_effect=AssertionError("network")):
            rc, out, err = self.run_cli([record], "--dry-run")
        self.assertEqual((rc, err), (0, ""))
        self.assertIn(str(self.weights / record["path"]), out)
        self.assertIn("2,100 bytes", out)
        self.assertIn(record["url"], out)
        self.assertFalse(self.weights.exists())

    def test_arcface_extracts_only_two_members_and_removes_archive(self):
        entries = {"det_10g.onnx": b"det" * 800, "w600k_r50.onnx": b"rec" * 900}
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, payload in entries.items():
                archive.writestr(name, payload)
            archive.writestr("other.onnx", b"not expected")
            archive.writestr("../outside.onnx", b"not a requested entry")
        arc = self.file_record("arcface/buffalo_l.zip", data.getvalue(), "arcface")
        members = [self.file_record(f"arcface/buffalo_l/{name}", payload, "arcface",
                                    archive_member=name, url=arc["url"])
                   for name, payload in entries.items()]
        rc, _, err = self.run_cli(members, "--only", "arcface", archives=[arc])
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(self.server.requests, [("/arcface/buffalo_l.zip", None)])
        self.assertEqual({p.name for p in (self.weights / "arcface/buffalo_l").iterdir()}, set(entries))
        for entry in members:
            self.assertEqual((self.weights / entry["path"]).read_bytes(), entries[entry["archive_member"]])
        self.assertFalse((self.weights / arc["path"]).exists())
        self.assertFalse((self.weights / "outside.onnx").exists())

    def test_verify_only_distinguishes_missing_and_wrong_hash(self):
        good = self.file_record("facenet/good.bin", b"good")
        wrong = self.file_record("facenet/wrong.bin", b"good")
        missing = self.file_record("facenet/missing.bin", b"good")
        self.write_local(good["path"], b"good")
        self.write_local(wrong["path"], b"bad!")
        rc, out, err = self.run_cli([good, wrong, missing], "--verify-only")
        self.assertEqual((rc, err), (1, ""))
        self.assertIn(f"OK {self.weights / good['path']}", out)
        self.assertIn(f"INVALID {self.weights / wrong['path']}: SHA-256 mismatch", out)
        self.assertIn(f"MISSING {self.weights / missing['path']}", out)
        self.assertFalse(self.server.requests)


    def test_overlapping_download_reports_active_lock(self):
        record = self.file_record("facenet/locked.bin", b"download")
        with download_weights.lock_root(self.weights):
            rc, _, err = self.run_cli([record])
        self.assertEqual(rc, 1)
        self.assertIn("Could not lock", err)
        self.assertFalse(self.server.requests)
        self.assertEqual(self.run_cli([record])[0], 0)

    def test_verify_only_accepts_caller_managed_symlink_layout(self):
        payload = b"existing checkpoint"
        record = self.file_record("facenet/model.bin", payload)
        cache = self.root / "existing cache"
        cache.mkdir()
        real_file = cache / "model.bin"
        real_file.write_bytes(payload)
        self.weights.mkdir()
        try:
            (self.weights / "facenet").symlink_to(cache, target_is_directory=True)
        except OSError as exc:
            self.skipTest(f"Directory symlinks are unavailable: {exc}")
        rc, out, err = self.run_cli([record], "--verify-only")
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("OK", out)
        rc, _, err = self.run_cli([record])
        self.assertEqual(rc, 1)
        self.assertIn("crosses a symbolic link", err)
        self.assertEqual(real_file.read_bytes(), payload)
        self.assertFalse(self.server.requests)

    def test_whisper_range_only_matches_standalone_layout(self):
        def safetensors(header, tensor_data):
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * ((-len(encoded)) % 8)
            return struct.pack("<Q", len(encoded)) + encoded + tensor_data

        # Exercise the real encoder-only extraction and its exact publication
        # against an upstream-shaped header, without using any model weights.
        upstream = {"model.decoder.test": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}
        reference = {}
        for i in range(401):
            key = f"tensor_{i}"
            upstream[f"model.encoder.{key}"] = {"dtype": "U8", "shape": [1], "data_offsets": [i + 2, i + 3]}
            reference[key] = {"dtype": "U8", "shape": [1], "data_offsets": [i, i + 1]}
        reference["__metadata__"] = {
            "format": "pt", "source_repository": "openai/whisper-large-v3",
            "source_revision": "06f233fe06e710322aca913c1bc4249a0d71fce1",
            "selection": "model.encoder.* only, names prefix removed",
        }
        tensor_data = bytes(i % 256 for i in range(401))
        upstream_bytes = safetensors(upstream, b"xx" + tensor_data)
        published = safetensors(reference, tensor_data)
        record = self.file_record(download_weights.WHISPER_ENCODER, published, "whisper13",
                                  http_path="/model.safetensors")
        self.server.payloads["/model.safetensors"] = upstream_bytes
        legacy_chunk = self.write_local("whisper-large-v3-encoder/parts/0000.bin", b"legacy")
        self.write_local("whisper-large-v3-encoder/parts/download_weights/0000.bin", b"interrupted")
        self.write_local("whisper-large-v3-encoder/parts/download_weights/.0000-abcd.part", b"temporary")
        rc, _, err = self.run_cli([record], "--only", "whisper13")
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual((self.weights / record["path"]).read_bytes(), published)
        self.assertEqual(legacy_chunk.read_bytes(), b"legacy")
        self.assertFalse((legacy_chunk.parent / "download_weights").exists())
        header_length = struct.unpack("<Q", upstream_bytes[:8])[0]
        start = 8 + header_length + 2
        end = start + len(tensor_data) - 1
        self.assertEqual(self.server.requests, [("/model.safetensors", "bytes=0-7"),
            ("/model.safetensors", f"bytes=8-{7 + header_length}"),
            ("/model.safetensors", f"bytes={start}-{end}")])


if __name__ == "__main__":
    unittest.main()
