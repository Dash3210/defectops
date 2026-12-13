"""Offline unit and integration tests for defectops.data.fetch."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import ValidationError

from defectops.data.fetch import (
    DEFAULT_MANIFEST_PATH,
    ChecksumMismatchError,
    ChecksumNotPinnedError,
    DatasetEntry,
    DatasetManifest,
    FetchError,
    InsecureUrlError,
    SecureRedirectHandler,
    extract_archive,
    fetch_all,
    fetch_dataset,
    file_sha256,
    load_manifest,
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _build_tar_bytes(
    members: list[tuple[str, bytes | None, bytes | None]],
    *,
    compression: Literal["", "gz", "xz"] = "",
) -> bytes:
    """Create an in-memory tar archive.

    Each tuple is (name, content_bytes_or_None, tar_type_or_None).
    When content_bytes is bytes, adds a regular file; when None and tar_type is
    SYMTYPE/LNKTYPE/FIFOTYPE, creates that special tar entry.
    """
    buf = io.BytesIO()
    mode: Literal["w:", "w:gz", "w:xz"]
    if compression == "gz":
        mode = "w:gz"
    elif compression == "xz":
        mode = "w:xz"
    else:
        mode = "w:"
    with tarfile.open(fileobj=buf, mode=mode) as tf:
        for name, content, tar_type in members:
            info = tarfile.TarInfo(name=name)
            if tar_type is not None:
                info.type = tar_type
                if tar_type in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                    info.linkname = "target.txt"
                tf.addfile(info)
            elif content is not None:
                info.size = len(content)
                tf.addfile(info, io.BytesIO(content))
            else:
                info.type = tarfile.DIRTYPE
                tf.addfile(info)
    return buf.getvalue()


@contextmanager
def _local_http_server(
    routes: dict[str, bytes],
    *,
    transient_failures: dict[str, list[int]] | None = None,
    redirects: dict[str, str] | None = None,
) -> Iterator[tuple[str, dict[str, int]]]:
    """Run an offline ThreadingHTTPServer bound to 127.0.0.1:0."""
    request_counts: dict[str, int] = {}
    remaining_failures: dict[str, list[int]] = {
        path: list(codes) for path, codes in (transient_failures or {}).items()
    }
    redirect_map = dict(redirects or {})
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            with lock:
                request_counts[self.path] = request_counts.get(self.path, 0) + 1
                failure_queue = remaining_failures.get(self.path)
                fail_code = failure_queue.pop(0) if failure_queue else None

            if fail_code is not None:
                self.send_response(fail_code)
                self.end_headers()
                self.wfile.write(b"transient error")
                return

            if self.path in redirect_map:
                self.send_response(302)
                self.send_header("Location", redirect_map[self.path])
                self.end_headers()
                return

            payload = routes.get(self.path)
            if payload is None:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"not found")
                return

            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", request_counts
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _make_entry(
    *,
    dataset: str = "sample_ds",
    url: str = "https://example.com/sample.tar.gz",
    filename: str = "sample.tar.gz",
    sha256: str | None = None,
    categories: tuple[str, ...] = ("cat_a",),
    license_name: str = "CC BY 4.0",
    homepage: str = "https://example.com",
    notes: str = "",
) -> DatasetEntry:
    return DatasetEntry(
        dataset=dataset,
        url=url,
        filename=filename,
        sha256=sha256,
        categories=categories,
        license=license_name,
        homepage=homepage,
        notes=notes,
    )


class TestDefaultManifest:
    """Validate the checked-in default dataset manifest."""

    def test_load_default_manifest_schema_and_entries(self) -> None:
        manifest = load_manifest(DEFAULT_MANIFEST_PATH)

        assert manifest.schema_version == "1.0"
        by_name = {entry.dataset: entry for entry in manifest.datasets}
        assert set(by_name) == {"mvtec_ad", "visa"}

        mvtec = by_name["mvtec_ad"]
        assert mvtec.filename == "mvtec_anomaly_detection.tar.xz"
        assert mvtec.sha256 == "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"
        assert mvtec.categories == ("metal_nut", "capsule", "cable", "tile")
        assert mvtec.license == "CC BY-NC-SA 4.0"
        assert mvtec.homepage == "https://www.mvtec.com/company/research/datasets/mvtec-ad"
        assert mvtec.url == (
            "https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/"
            "resolve/main/mvtec_anomaly_detection.tar.xz"
        )

        visa = by_name["visa"]
        assert visa.filename == "VisA_20220922.tar"
        assert visa.sha256 == "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362"
        assert visa.categories == ("pcb1", "pcb2")
        assert visa.license == "CC BY 4.0"
        assert visa.homepage == "https://github.com/amazon-science/spot-diff"
        assert visa.url == "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar"


class TestManifestValidation:
    """Validate Pydantic schema enforcement on DatasetEntry and DatasetManifest."""

    @pytest.mark.parametrize(
        "bad_sha",
        [
            "abc123",
            "A" * 64,
            "g" * 64,
            "0" * 63,
            "0" * 65,
            f"{'a' * 64}\n",
        ],
    )
    def test_rejects_invalid_sha256(self, bad_sha: str) -> None:
        with pytest.raises(ValidationError):
            _make_entry(sha256=bad_sha)

    @pytest.mark.parametrize(
        "bad_filename",
        [
            "",
            ".",
            "..",
            "../evil.tar",
            "dir/file.tar",
            r"dir\file.tar",
            "a..b.tar",
            "C:evil.tar",
        ],
    )
    def test_rejects_invalid_filename(self, bad_filename: str) -> None:
        with pytest.raises(ValidationError):
            _make_entry(filename=bad_filename)

    @pytest.mark.parametrize(
        "bad_url",
        [
            "file:///etc/passwd",
            "ftp://example.com/data.tar",
            "javascript:alert(1)",
            "example.com/data.tar",
            "https://",
        ],
    )
    def test_rejects_non_http_url_schemes(self, bad_url: str) -> None:
        with pytest.raises(ValidationError):
            _make_entry(url=bad_url)

    def test_rejects_duplicate_dataset_names(self) -> None:
        e1 = _make_entry(dataset="dup", filename="a.tar")
        e2 = _make_entry(dataset="dup", filename="b.tar")
        with pytest.raises(ValidationError):
            DatasetManifest(schema_version="1.0", datasets=(e1, e2))

    def test_rejects_duplicate_filenames(self) -> None:
        e1 = _make_entry(dataset="ds1", filename="same.tar")
        e2 = _make_entry(dataset="ds2", filename="same.tar")
        with pytest.raises(ValidationError):
            DatasetManifest(schema_version="1.0", datasets=(e1, e2))

    def test_models_are_frozen_and_forbid_extra_fields(self) -> None:
        entry = _make_entry()
        with pytest.raises(ValidationError):
            entry.dataset = "mutated"
        with pytest.raises(ValidationError):
            DatasetEntry.model_validate(
                {
                    "dataset": "x",
                    "url": "https://example.com/x.tar",
                    "filename": "x.tar",
                    "sha256": None,
                    "categories": ("a",),
                    "license": "MIT",
                    "homepage": "https://example.com",
                    "unexpected": "nope",
                }
            )


class TestFetchSecurityAndIntegrity:
    """Test fail-closed SHA-256 pinning, HTTPS enforcement, idempotency, and retries."""

    def test_fail_closed_when_sha256_not_pinned(self, tmp_path: Path) -> None:
        entry = _make_entry(sha256=None)
        with pytest.raises(ChecksumNotPinnedError):
            fetch_dataset(entry, tmp_path, allow_unpinned=False)

    def test_happy_path_download_verify_and_idempotent_second_call(self, tmp_path: Path) -> None:
        payload = _build_tar_bytes([("metal_nut/000.txt", b"ok", None)], compression="gz")
        digest = _sha256_bytes(payload)

        with _local_http_server({"/sample.tar.gz": payload}) as (base_url, counts):
            entry = _make_entry(
                dataset="sample_ds",
                url=f"{base_url}/sample.tar.gz",
                filename="sample.tar.gz",
                sha256=digest,
            )

            first = fetch_dataset(entry, tmp_path, allow_local_http=True)
            assert first.dataset == "sample_ds"
            assert first.archive_path == tmp_path / "sample.tar.gz"
            assert first.sha256 == digest
            assert first.bytes_downloaded == len(payload)
            assert first.skipped_existing is False
            assert first.extracted_dir is None
            assert file_sha256(first.archive_path) == digest
            assert not (tmp_path / "sample.tar.gz.part").exists()
            assert counts["/sample.tar.gz"] == 1

            second = fetch_dataset(entry, tmp_path, allow_local_http=True)
            assert second.skipped_existing is True
            assert second.bytes_downloaded == 0
            assert second.sha256 == digest
            assert counts["/sample.tar.gz"] == 1

    def test_existing_corrupted_file_raises_unless_forced(self, tmp_path: Path) -> None:
        payload = b"valid archive bytes"
        digest = _sha256_bytes(payload)
        target = tmp_path / "sample.tar"
        target.write_bytes(b"corrupted bytes")

        with _local_http_server({"/sample.tar": payload}) as (base_url, counts):
            entry = _make_entry(
                url=f"{base_url}/sample.tar",
                filename="sample.tar",
                sha256=digest,
            )
            with pytest.raises(ChecksumMismatchError):
                fetch_dataset(entry, tmp_path, allow_local_http=True, force=False)
            assert counts.get("/sample.tar", 0) == 0

            refetched = fetch_dataset(entry, tmp_path, allow_local_http=True, force=True)
            assert refetched.skipped_existing is False
            assert refetched.sha256 == digest
            assert target.read_bytes() == payload
            assert counts["/sample.tar"] == 1

    def test_checksum_mismatch_raises_and_leaves_no_artifacts(self, tmp_path: Path) -> None:
        payload = b"unexpected payload bytes"
        wrong_sha = "0" * 64

        with _local_http_server({"/bad.tar": payload}) as (base_url, _counts):
            entry = _make_entry(
                url=f"{base_url}/bad.tar",
                filename="bad.tar",
                sha256=wrong_sha,
            )
            with pytest.raises(ChecksumMismatchError):
                fetch_dataset(entry, tmp_path, allow_local_http=True)

        assert not (tmp_path / "bad.tar").exists()
        assert not (tmp_path / "bad.tar.part").exists()

    def test_retry_backoff_succeeds_after_two_503_responses(self, tmp_path: Path) -> None:
        payload = b"recovered after transient 503"
        digest = _sha256_bytes(payload)

        with _local_http_server(
            {"/flaky.tar": payload},
            transient_failures={"/flaky.tar": [503, 503]},
        ) as (base_url, counts):
            entry = _make_entry(
                url=f"{base_url}/flaky.tar",
                filename="flaky.tar",
                sha256=digest,
            )
            result = fetch_dataset(
                entry,
                tmp_path,
                allow_local_http=True,
                max_retries=3,
                backoff_sec=0.01,
            )

            assert result.sha256 == digest
            assert result.bytes_downloaded == len(payload)
            assert counts["/flaky.tar"] == 3

    def test_rejects_non_https_remote_url(self, tmp_path: Path) -> None:
        entry = _make_entry(
            url="http://example.com/archive.tar",
            filename="archive.tar",
            sha256="a" * 64,
        )
        with pytest.raises(InsecureUrlError):
            fetch_dataset(entry, tmp_path, allow_local_http=False)
        with pytest.raises(InsecureUrlError):
            fetch_dataset(entry, tmp_path, allow_local_http=True)

    def test_rejects_local_http_without_opt_in(self, tmp_path: Path) -> None:
        entry = _make_entry(
            url="http://127.0.0.1:8000/archive.tar",
            filename="archive.tar",
            sha256="a" * 64,
        )
        with pytest.raises(InsecureUrlError):
            fetch_dataset(entry, tmp_path, allow_local_http=False)

    def test_rejects_https_to_http_redirect_downgrade(self) -> None:
        handler = SecureRedirectHandler(allow_local_http=True)
        req = urllib.request.Request("https://example.com/archive.tar")
        with pytest.raises(InsecureUrlError):
            handler.redirect_request(
                req,
                io.BytesIO(),
                302,
                "Found",
                HTTPMessage(),
                "http://example.com/archive.tar",
            )
        with pytest.raises(InsecureUrlError):
            handler.redirect_request(
                req,
                io.BytesIO(),
                302,
                "Found",
                HTTPMessage(),
                "http://127.0.0.1/archive.tar",
            )

    def test_non_retryable_404_fails_immediately_without_retries(self, tmp_path: Path) -> None:
        with _local_http_server({}) as (base_url, counts):
            entry = _make_entry(
                url=f"{base_url}/missing.tar",
                filename="missing.tar",
                sha256="a" * 64,
            )
            with pytest.raises(FetchError, match="HTTP 404"):
                fetch_dataset(
                    entry,
                    tmp_path,
                    allow_local_http=True,
                    max_retries=3,
                    backoff_sec=0.01,
                )
            assert counts["/missing.tar"] == 1
        assert not (tmp_path / "missing.tar.part").exists()

    def test_rejects_redirect_from_local_http_to_remote_http(self, tmp_path: Path) -> None:
        with _local_http_server(
            {},
            redirects={"/redir.tar": "http://example.com/evil.tar"},
        ) as (base_url, _counts):
            entry = _make_entry(
                url=f"{base_url}/redir.tar",
                filename="redir.tar",
                sha256="a" * 64,
            )
            with pytest.raises(InsecureUrlError):
                fetch_dataset(entry, tmp_path, allow_local_http=True, max_retries=1)

    def test_fetch_dataset_with_extract_and_allow_unpinned(self, tmp_path: Path) -> None:
        payload = _build_tar_bytes([("pcb1/img.txt", b"hello", None)], compression="gz")
        digest = _sha256_bytes(payload)

        with _local_http_server({"/pcb.tar.gz": payload}) as (base_url, _counts):
            entry = _make_entry(
                dataset="visa_mini",
                url=f"{base_url}/pcb.tar.gz",
                filename="pcb.tar.gz",
                sha256=None,
            )
            result = fetch_dataset(
                entry,
                tmp_path,
                extract=True,
                allow_unpinned=True,
                allow_local_http=True,
            )

        assert result.sha256 == digest
        assert result.extracted_dir == tmp_path / "visa_mini"
        assert (tmp_path / "visa_mini" / "pcb1" / "img.txt").read_bytes() == b"hello"


class TestExtractArchive:
    """Test safe tar extraction and traversal/link/device rejection."""

    @pytest.mark.parametrize(
        "suffix,compression",
        [(".tar", ""), (".tar.gz", "gz"), (".tar.xz", "xz")],
    )
    def test_extracts_valid_archives(
        self, tmp_path: Path, suffix: str, compression: Literal["", "gz", "xz"]
    ) -> None:
        archive_bytes = _build_tar_bytes(
            [
                ("subdir", None, None),
                ("subdir/data.txt", b"surface-ok", None),
            ],
            compression=compression,
        )
        archive_path = tmp_path / f"good{suffix}"
        archive_path.write_bytes(archive_bytes)
        dest_dir = tmp_path / "out"

        extracted = extract_archive(archive_path, dest_dir)
        assert extracted == dest_dir
        assert (dest_dir / "subdir" / "data.txt").read_bytes() == b"surface-ok"

    def test_rejects_path_traversal_without_writing_outside(self, tmp_path: Path) -> None:
        archive_bytes = _build_tar_bytes(
            [
                ("safe.txt", b"should-not-be-written", None),
                ("../evil.txt", b"pwned", None),
            ],
            compression="gz",
        )
        archive_path = tmp_path / "traversal.tar.gz"
        archive_path.write_bytes(archive_bytes)
        dest_dir = tmp_path / "dest"

        with pytest.raises((FetchError, ValueError)):
            extract_archive(archive_path, dest_dir)

        assert not (tmp_path / "evil.txt").exists()
        assert not (dest_dir / "safe.txt").exists()

    def test_rejects_absolute_path_member(self, tmp_path: Path) -> None:
        archive_bytes = _build_tar_bytes([("/etc/passwd", b"root:x:0:0", None)])
        archive_path = tmp_path / "abs.tar"
        archive_path.write_bytes(archive_bytes)
        dest_dir = tmp_path / "dest"

        with pytest.raises((FetchError, ValueError)):
            extract_archive(archive_path, dest_dir)

    @pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE])
    def test_rejects_symlink_hardlink_and_fifo_members(
        self, tmp_path: Path, link_type: bytes
    ) -> None:
        archive_bytes = _build_tar_bytes([("bad_entry", None, link_type)])
        archive_path = tmp_path / "special.tar"
        archive_path.write_bytes(archive_bytes)
        dest_dir = tmp_path / "dest"

        with pytest.raises((FetchError, ValueError)):
            extract_archive(archive_path, dest_dir)


    def test_rejects_unsupported_archive_extension(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "archive.zip"
        bad_file.write_bytes(b"PK\x03\x04")
        with pytest.raises(FetchError, match="Unsupported archive format"):
            extract_archive(bad_file, tmp_path / "dest")

    def test_rejects_backslash_traversal_member(self, tmp_path: Path) -> None:
        archive_bytes = _build_tar_bytes([(r"..\evil.txt", b"pwned", None)])
        archive_path = tmp_path / "win_trav.tar"
        archive_path.write_bytes(archive_bytes)
        with pytest.raises(FetchError):
            extract_archive(archive_path, tmp_path / "dest")
        assert not (tmp_path / "evil.txt").exists()


class TestFetchAll:
    """Test manifest-driven batch fetching and dataset selection validation."""

    def test_fetch_all_fetches_selected_dataset_and_rejects_unknown(self, tmp_path: Path) -> None:
        payload = _build_tar_bytes([("tile/a.txt", b"tile-data", None)])
        digest = _sha256_bytes(payload)

        with _local_http_server({"/tile.tar": payload}) as (base_url, counts):
            manifest_path = tmp_path / "manifest.json"
            manifest_data = {
                "schema_version": "1.0",
                "datasets": [
                    {
                        "dataset": "tile_ds",
                        "url": f"{base_url}/tile.tar",
                        "filename": "tile.tar",
                        "sha256": digest,
                        "categories": ["tile"],
                        "license": "CC BY 4.0",
                        "homepage": "https://example.com/tile",
                        "notes": "",
                    },
                    {
                        "dataset": "other_ds",
                        "url": f"{base_url}/other.tar",
                        "filename": "other.tar",
                        "sha256": None,
                        "categories": ["pcb1"],
                        "license": "CC BY 4.0",
                        "homepage": "https://example.com/other",
                        "notes": "",
                    },
                ],
            }
            manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
            raw_dir = tmp_path / "raw"

            with pytest.raises(ValueError, match="missing_ds"):
                fetch_all(
                    manifest_path=manifest_path,
                    raw_dir=raw_dir,
                    datasets=["missing_ds"],
                    allow_local_http=True,
                )

            results = fetch_all(
                manifest_path=manifest_path,
                raw_dir=raw_dir,
                datasets=["tile_ds"],
                extract=True,
                allow_local_http=True,
            )
            assert len(results) == 1
            assert results[0].dataset == "tile_ds"
            assert results[0].sha256 == digest
            assert (raw_dir / "tile_ds" / "tile" / "a.txt").read_bytes() == b"tile-data"
            assert counts["/tile.tar"] == 1
