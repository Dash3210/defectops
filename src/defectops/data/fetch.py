"""Verified, fail-closed dataset archive fetching and safe tar extraction."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from http.client import HTTPMessage
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_MANIFEST_PATH: Path = Path(__file__).with_name("manifest.json")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LOCAL_HTTP_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})
_DOWNLOAD_CHUNK_SIZE: int = 1024 * 1024
_USER_AGENT: str = "defectops-fetcher/0.1"


class FetchError(RuntimeError):
    """Base error raised for dataset fetch or extraction failures."""


class ChecksumMismatchError(FetchError):
    """Raised when an archive SHA-256 digest does not match the pinned manifest value."""


class ChecksumNotPinnedError(FetchError):
    """Raised when attempting to fetch a dataset without a pinned SHA-256 checksum."""


class InsecureUrlError(FetchError):
    """Raised when a URL uses an insecure scheme or attempts an HTTPS->HTTP downgrade."""


def _validate_single_path_component(value: str, field_name: str) -> str:
    """Validate that a string is a safe single path component with no traversal."""
    if (
        not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or ".." in value
        or ":" in value
        or "\x00" in value
        or PurePosixPath(value).name != value
        or PureWindowsPath(value).name != value
    ):
        raise ValueError(
            f"{field_name} must be a single safe basename without path separators or '..': "
            f"{value!r}"
        )
    return value


class DatasetEntry(BaseModel):
    """Immutable manifest specification for a single benchmark dataset archive."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str = Field(min_length=1)
    url: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    sha256: str | None
    categories: tuple[str, ...]
    license: str = Field(min_length=1)
    homepage: str = Field(min_length=1)
    notes: str = ""

    @field_validator("dataset")
    @classmethod
    def _validate_dataset(cls, value: str) -> str:
        return _validate_single_path_component(value, "dataset")

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        return _validate_single_path_component(value, "filename")

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        if not (value.startswith("https://") or value.startswith("http://")):
            raise ValueError(f"url must start with 'https://' or 'http://', got {value!r}")
        parsed = urllib.parse.urlsplit(value)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            raise ValueError(f"url must be a valid HTTP(S) URL with a hostname, got {value!r}")
        return value

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _SHA256_RE.fullmatch(value) is None:
            raise ValueError(
                f"sha256 must be a 64-character lowercase hex string or null, got {value!r}"
            )
        return value

    @field_validator("categories")
    @classmethod
    def _validate_categories(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for category in value:
            if not category:
                raise ValueError("categories must not contain empty strings")
        return value


class DatasetManifest(BaseModel):
    """Immutable top-level dataset manifest with uniqueness guarantees."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(min_length=1)
    datasets: tuple[DatasetEntry, ...]

    @field_validator("datasets")
    @classmethod
    def _validate_unique_entries(
        cls,
        value: tuple[DatasetEntry, ...],
    ) -> tuple[DatasetEntry, ...]:
        seen_datasets: set[str] = set()
        seen_filenames: set[str] = set()
        for entry in value:
            if entry.dataset in seen_datasets:
                raise ValueError(f"Duplicate dataset name in manifest: {entry.dataset!r}")
            if entry.filename in seen_filenames:
                raise ValueError(f"Duplicate archive filename in manifest: {entry.filename!r}")
            seen_datasets.add(entry.dataset)
            seen_filenames.add(entry.filename)
        return value


class FetchResult(BaseModel):
    """Immutable result summary for a single dataset fetch operation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str = Field(min_length=1)
    archive_path: Path
    sha256: str = Field(min_length=64, max_length=64)
    bytes_downloaded: int = Field(ge=0)
    skipped_existing: bool
    extracted_dir: Path | None = None


def _validate_download_url(url: str, *, allow_local_http: bool) -> None:
    """Enforce HTTPS-only downloads, with opt-in HTTP restricted to loopback hosts."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    if scheme not in {"https", "http"} or not host:
        raise InsecureUrlError(f"Refusing non-HTTP(S) or hostless URL: {url!r}")

    if scheme == "http" and not (allow_local_http and host in _LOCAL_HTTP_HOSTS):
        raise InsecureUrlError(
            f"Refusing insecure HTTP URL {url!r}; HTTPS is required "
            "(local HTTP requires allow_local_http=True and host 127.0.0.1/localhost)."
        )


class SecureRedirectHandler(urllib.request.HTTPRedirectHandler):
    """HTTP redirect handler that blocks protocol downgrades and non-HTTPS targets."""

    def __init__(self, *, allow_local_http: bool = False) -> None:
        super().__init__()
        self._allow_local_http = allow_local_http

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        source_scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
        target_scheme = urllib.parse.urlsplit(resolved_url).scheme.lower()

        if source_scheme == "https" and target_scheme != "https":
            raise InsecureUrlError(
                f"Refusing HTTPS downgrade redirect from {req.full_url!r} to {resolved_url!r}"
            )

        _validate_download_url(resolved_url, allow_local_http=self._allow_local_http)
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> DatasetManifest:
    """Load and validate a dataset manifest JSON file."""
    return DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def file_sha256(path: Path, chunk_size: int = _DOWNLOAD_CHUNK_SIZE) -> str:
    """Compute the lowercase hex SHA-256 digest of a file using streaming reads."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _tar_read_mode(archive_path: Path) -> Literal["r:", "r:gz", "r:xz"]:
    """Determine the explicit tarfile read mode from the archive filename."""
    lower_name = archive_path.name.lower()
    if lower_name.endswith(".tar.xz"):
        return "r:xz"
    if lower_name.endswith((".tar.gz", ".tgz")):
        return "r:gz"
    if lower_name.endswith(".tar"):
        return "r:"
    raise FetchError(
        f"Unsupported archive format for {archive_path.name!r}; "
        "expected .tar, .tar.xz, .tar.gz, or .tgz."
    )


def _validate_tar_member(member: tarfile.TarInfo, dest_root: Path) -> Path:
    """Validate a single tar member and return its resolved extraction path."""
    name = member.name
    if member.issym() or member.islnk():
        raise FetchError(f"Refusing link member in archive: {name!r}")
    if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
        raise FetchError(f"Refusing device/FIFO member in archive: {name!r}")
    if not (member.isfile() or member.isdir()):
        raise FetchError(f"Refusing unsupported tar member type for {name!r}")

    if not name or "\x00" in name or "\\" in name or ":" in name:
        raise FetchError(f"Refusing unsafe archive member path: {name!r}")

    posix_path = PurePosixPath(name)
    win_path = PureWindowsPath(name)
    if (
        name.startswith(("/", "\\"))
        or posix_path.is_absolute()
        or win_path.is_absolute()
        or bool(win_path.drive)
        or ".." in posix_path.parts
        or ".." in win_path.parts
    ):
        raise FetchError(f"Refusing path traversal or absolute member in archive: {name!r}")

    clean_parts = tuple(part for part in posix_path.parts if part not in {"", "."})
    if not clean_parts:
        if member.isdir():
            return dest_root
        raise FetchError(f"Refusing empty file member path in archive: {name!r}")

    target = (dest_root / PurePosixPath(*clean_parts)).resolve()
    try:
        target.relative_to(dest_root)
    except ValueError as exc:
        raise FetchError(
            f"Refusing archive member escaping destination directory: {name!r}"
        ) from exc
    return target


def extract_archive(archive_path: Path, dest_dir: Path) -> Path:
    """Safely inspect and extract a tar archive (.tar, .tar.xz, .tar.gz, .tgz).

    Inspects every TarInfo member before extracting any bytes to disk so that
    archives containing path traversal, absolute paths, links, or device/FIFO
    entries fail atomically without writing partial output.
    """
    if not archive_path.is_file():
        raise FetchError(f"Archive file does not exist: {archive_path}")

    mode = _tar_read_mode(archive_path)
    dest_root = dest_dir.resolve()

    try:
        with tarfile.open(archive_path, mode=mode) as tf:
            members = tf.getmembers()
            validated_targets: list[tuple[tarfile.TarInfo, Path]] = [
                (member, _validate_tar_member(member, dest_root)) for member in members
            ]

            dest_root.mkdir(parents=True, exist_ok=True)
            for member, target in validated_targets:
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        raise FetchError(f"Unable to read regular file member: {member.name!r}")
                    with src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=_DOWNLOAD_CHUNK_SIZE)
    except tarfile.TarError as exc:
        raise FetchError(f"Failed to extract archive {archive_path}: {exc}") from exc

    return dest_dir


def _is_transient_http_error(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


def _stream_download_with_retries(
    *,
    dataset: str,
    url: str,
    part_path: Path,
    allow_local_http: bool,
    max_retries: int,
    backoff_sec: float,
    timeout_sec: float,
) -> tuple[str, int]:
    """Stream-download URL to part_path with retries, returning (sha256, bytes_downloaded)."""
    opener = urllib.request.build_opener(SecureRedirectHandler(allow_local_http=allow_local_http))

    for attempt in range(max_retries):
        part_path.unlink(missing_ok=True)
        digest = hashlib.sha256()
        bytes_downloaded = 0

        try:
            request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with opener.open(request, timeout=timeout_sec) as response:
                _validate_download_url(response.geturl(), allow_local_http=allow_local_http)
                with part_path.open("wb") as dst:
                    while chunk := response.read(_DOWNLOAD_CHUNK_SIZE):
                        dst.write(chunk)
                        digest.update(chunk)
                        bytes_downloaded += len(chunk)
            return digest.hexdigest(), bytes_downloaded
        except InsecureUrlError:
            part_path.unlink(missing_ok=True)
            raise
        except urllib.error.HTTPError as exc:
            part_path.unlink(missing_ok=True)
            if _is_transient_http_error(exc.code) and attempt + 1 < max_retries:
                time.sleep(backoff_sec * (2**attempt))
                continue
            raise FetchError(f"HTTP {exc.code} while fetching {dataset!r} from {url!r}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            part_path.unlink(missing_ok=True)
            if attempt + 1 < max_retries:
                time.sleep(backoff_sec * (2**attempt))
                continue
            raise FetchError(f"Failed to fetch {dataset!r} from {url!r}: {exc}") from exc

    raise FetchError(f"Exhausted retries while fetching {dataset!r} from {url!r}")


def fetch_dataset(
    entry: DatasetEntry,
    raw_dir: Path,
    *,
    force: bool = False,
    extract: bool = False,
    allow_unpinned: bool = False,
    allow_local_http: bool = False,
    max_retries: int = 3,
    backoff_sec: float = 0.5,
    timeout_sec: float = 30.0,
) -> FetchResult:
    """Download, verify, and optionally extract a single dataset archive."""
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")
    if backoff_sec < 0:
        raise ValueError(f"backoff_sec must be >= 0, got {backoff_sec}")
    if timeout_sec <= 0:
        raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")

    if entry.sha256 is None and not allow_unpinned:
        raise ChecksumNotPinnedError(
            f"Dataset {entry.dataset!r} does not have a pinned SHA-256 checksum in the manifest. "
            "Pin sha256 or pass allow_unpinned=True explicitly."
        )

    _validate_download_url(entry.url, allow_local_http=allow_local_http)

    raw_dir.mkdir(parents=True, exist_ok=True)
    target_path = raw_dir / entry.filename
    part_path = target_path.with_suffix(target_path.suffix + ".part")

    if target_path.exists() and not force:
        existing_hash = file_sha256(target_path)
        if entry.sha256 is not None and existing_hash != entry.sha256:
            raise ChecksumMismatchError(
                f"Existing archive {target_path} failed SHA-256 verification for "
                f"{entry.dataset!r}: expected {entry.sha256}, got {existing_hash}."
            )
        extracted_dir = extract_archive(target_path, raw_dir / entry.dataset) if extract else None
        return FetchResult(
            dataset=entry.dataset,
            archive_path=target_path,
            sha256=existing_hash,
            bytes_downloaded=0,
            skipped_existing=True,
            extracted_dir=extracted_dir,
        )

    actual_hash, bytes_downloaded = _stream_download_with_retries(
        dataset=entry.dataset,
        url=entry.url,
        part_path=part_path,
        allow_local_http=allow_local_http,
        max_retries=max_retries,
        backoff_sec=backoff_sec,
        timeout_sec=timeout_sec,
    )

    if entry.sha256 is not None and actual_hash != entry.sha256:
        part_path.unlink(missing_ok=True)
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {entry.dataset!r}: expected {entry.sha256}, got {actual_hash}."
        )

    try:
        os.replace(part_path, target_path)
    except OSError:
        part_path.unlink(missing_ok=True)
        raise

    extracted_dir = extract_archive(target_path, raw_dir / entry.dataset) if extract else None
    return FetchResult(
        dataset=entry.dataset,
        archive_path=target_path,
        sha256=actual_hash,
        bytes_downloaded=bytes_downloaded,
        skipped_existing=False,
        extracted_dir=extracted_dir,
    )


def fetch_all(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    raw_dir: Path = Path("data/raw"),
    *,
    datasets: Sequence[str] | None = None,
    force: bool = False,
    extract: bool = False,
    allow_unpinned: bool = False,
    allow_local_http: bool = False,
) -> tuple[FetchResult, ...]:
    """Fetch all or a validated subset of datasets listed in a manifest."""
    manifest = load_manifest(manifest_path)
    by_name = {entry.dataset: entry for entry in manifest.datasets}

    if datasets is None:
        selected = manifest.datasets
    else:
        unknown = [name for name in datasets if name not in by_name]
        if unknown:
            raise ValueError(
                f"Unknown dataset(s) requested: {unknown}; available: {sorted(by_name)}"
            )
        selected = tuple(by_name[name] for name in dict.fromkeys(datasets))

    results = [
        fetch_dataset(
            entry,
            raw_dir,
            force=force,
            extract=extract,
            allow_unpinned=allow_unpinned,
            allow_local_http=allow_local_http,
        )
        for entry in selected
    ]
    return tuple(results)
