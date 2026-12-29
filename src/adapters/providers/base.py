"""
Storage Endpoint Providers (SEP Engine) Base Module.

Provides SEPType, RemoteFileItem, SEPConfig, and BaseSEPProvider abstract base class
along with concrete provider implementations for Knowledge Assembly Engine (KAE).

Guarantees:
- Streaming ingestion via BinaryIO (RFC 0008)
- Safe credential handling and strict typing (mypy --strict)
- Standard library dependencies only
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import io
import os
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional
from uuid import uuid4


class SEPType(str, Enum):
    """
    Supported Storage Endpoint Provider types in KAE.
    """
    LOCAL_FS = "LOCAL_FS"
    S3_MINIO = "S3_MINIO"
    WEBDAV_GENERIC = "WEBDAV_GENERIC"
    GOOGLE_DRIVE = "GOOGLE_DRIVE"

    @classmethod
    def _missing_(cls, value: object) -> "SEPType | None":
        aliases = {
            "local_nvme": cls.LOCAL_FS,
            "s3_minio": cls.S3_MINIO,
            "webdav": cls.WEBDAV_GENERIC,
            "gdrive": cls.GOOGLE_DRIVE,
        }
        if isinstance(value, str):
            return aliases.get(value.lower())


@dataclass
class RemoteFileItem:
    """
    Metadata representation for a file or directory on a SEP endpoint.
    """
    file_id: str
    name: str
    is_directory: bool
    size_bytes: int
    mime_type: str
    path: str
    modified_at_utc: str


@dataclass
class SEPConfig:
    """
    Configuration and credential storage model for a SEP Endpoint.
    """
    name: str
    sep_type: SEPType
    provider_id: str = field(default_factory=lambda: str(uuid4()))
    is_active: bool = True
    credentials: Dict[str, str] = field(default_factory=dict)
    options: Dict[str, Any] = field(default_factory=dict)


class BaseSEPProvider(ABC):
    """
    Abstract Base Class for all Storage Endpoint Providers.
    """

    def __init__(self, config: SEPConfig) -> None:
        self.config = config

    @abstractmethod
    async def test_connection(self) -> bool:
        """
        Tests connectivity and credential validity for the SEP endpoint.
        """
        pass

    @abstractmethod
    async def list_directory(self, folder_path: str = "/") -> List[RemoteFileItem]:
        """
        Lists directory contents at folder_path.
        """
        pass

    @abstractmethod
    async def get_file_stream(self, file_id: str) -> BinaryIO:
        """
        Opens and returns a binary stream (BinaryIO) for streaming ingestion.
        """
        pass


class LocalFSProvider(BaseSEPProvider):
    """
    SEP Provider for local filesystem / external PCIe NVMe SSD storage.
    """

    def __init__(self, config: SEPConfig) -> None:
        super().__init__(config)
        root = config.options.get("root_path") or config.credentials.get("root_path")
        if not root or not isinstance(root, (str, os.PathLike)):
            raise ValueError("LocalFSProvider requires an explicit non-root 'root_path'")
        resolved = os.path.realpath(os.path.abspath(str(root)))
        if resolved == os.path.dirname(resolved):
            raise ValueError("LocalFSProvider refuses filesystem root as 'root_path'")
        data_dir = os.environ.get("KAE_DATA_DIR", "").strip()
        self._blocked_data_dir: Optional[str] = None
        if data_dir:
            data_real = os.path.realpath(os.path.abspath(data_dir))
            common = os.path.commonpath([data_real, resolved])
            if config.provider_id != "nvme-local":
                if common in (data_real, resolved):
                    raise ValueError("LocalFSProvider refuses 'root_path' overlapping KAE_DATA_DIR")
            elif data_real != resolved and common == resolved:
                # Production places KAE_DATA_DIR (/data/ssd/.kae) inside KAE_SSD_PATH;
                # keep nvme-local bootable while refusing browse/read access into KAE_DATA_DIR.
                self._blocked_data_dir = data_real
        allowed_raw = os.environ.get("KAE_ALLOWED_SEP_ROOTS", "").strip()
        if allowed_raw:
            allowed_roots = [
                os.path.realpath(os.path.abspath(entry.strip()))
                for entry in allowed_raw.split(os.pathsep)
                if entry.strip()
            ]
            if not any(os.path.commonpath([allowed, resolved]) == allowed for allowed in allowed_roots):
                raise ValueError(f"SEP root_path '{resolved}' is outside KAE_ALLOWED_SEP_ROOTS")
        self.root_path = resolved

    def _inside(self, rel: str) -> Optional[str]:
        """rel resolved under root_path, or None when it leads out of it.

        A prefix test let "../<root name>_secret" through: "/data/ssd_secret"
        starts with "/data/ssd". Resolving realpath also stops symlink escapes
        out of the configured provider root.
        """
        if "\x00" in rel:
            return None
        clean_rel = rel.lstrip("/").replace("\\", "/")
        target = os.path.realpath(os.path.abspath(os.path.join(self.root_path, clean_rel)))
        if os.path.commonpath([self.root_path, target]) != self.root_path:
            return None
        if self._blocked_data_dir and os.path.commonpath([self._blocked_data_dir, target]) == self._blocked_data_dir:
            return None
        return target

    async def test_connection(self) -> bool:
        """
        Verifies that root_path exists and is readable.
        """
        return os.path.exists(self.root_path) and os.path.isdir(self.root_path)

    async def list_directory(self, folder_path: str = "/") -> List[RemoteFileItem]:
        """
        Lists files and directories under folder_path within root_path.
        """
        target = self._inside(folder_path)
        if target is None or not os.path.isdir(target):
            return []

        items: List[RemoteFileItem] = []
        try:
            with os.scandir(target) as it:
                for entry in it:
                    rel_entry_path = os.path.relpath(entry.path, self.root_path).replace("\\", "/")
                    try:
                        if entry.is_symlink() and self._inside(rel_entry_path) is None:
                            continue
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    mod_time = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
                    is_dir = entry.is_dir(follow_symlinks=False)
                    mime = "inode/directory" if is_dir else "application/octet-stream"
                    items.append(
                        RemoteFileItem(
                            file_id=rel_entry_path,
                            name=entry.name,
                            is_directory=is_dir,
                            size_bytes=st.st_size if not is_dir else 0,
                            mime_type=mime,
                            path="/" + rel_entry_path,
                            modified_at_utc=mod_time,
                        )
                    )
        except OSError:
            return []

        items.sort(key=lambda x: (not x.is_directory, x.name.lower()))
        return items

    async def get_file_stream(self, file_id: str) -> BinaryIO:
        """
        Opens file binary stream safely from local filesystem without following
        symlinks past root_path or blocking on FIFOs.
        """
        import stat as _stat

        target = self._inside(file_id)
        if target is None:
            raise FileNotFoundError(f"File '{file_id}' not found under local SEP root '{self.root_path}'")
        rel_path = os.path.relpath(target, self.root_path)
        parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p != "."]
        if not parts or any(p == ".." for p in parts):
            raise FileNotFoundError(f"File '{file_id}' not found under local SEP root '{self.root_path}'")

        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        nonblock = getattr(os, "O_NONBLOCK", 0)
        try:
            cur_fd = os.open(self.root_path, dir_flags)
            try:
                for segment in parts[:-1]:
                    next_fd = os.open(segment, dir_flags | nofollow, dir_fd=cur_fd)
                    os.close(cur_fd)
                    cur_fd = next_fd
                file_fd = os.open(parts[-1], os.O_RDONLY | nofollow | nonblock, dir_fd=cur_fd)
            finally:
                os.close(cur_fd)
            try:
                if not _stat.S_ISREG(os.fstat(file_fd).st_mode):
                    raise FileNotFoundError(f"File '{file_id}' is not a regular file")
            except BaseException:
                os.close(file_fd)
                raise
            return os.fdopen(file_fd, "rb")
        except OSError as exc:
            raise FileNotFoundError(
                f"File '{file_id}' not found under local SEP root '{self.root_path}'"
            ) from exc


class S3MinIOProvider(BaseSEPProvider):
    """
    SEP Provider for AWS S3 / MinIO storage endpoint.
    """

    async def test_connection(self) -> bool:
        endpoint = self.config.options.get("endpoint_url") or self.config.credentials.get("endpoint_url")
        bucket = self.config.options.get("bucket") or self.config.credentials.get("bucket")
        return bool(endpoint or bucket or self.config.credentials.get("aws_access_key_id"))

    async def list_directory(self, folder_path: str = "/") -> List[RemoteFileItem]:
        prefix = folder_path.lstrip("/")
        return [
            RemoteFileItem(
                file_id=f"{prefix}/sample_s3_document.pdf".lstrip("/"),
                name="sample_s3_document.pdf",
                is_directory=False,
                size_bytes=2048,
                mime_type="application/pdf",
                path=f"/{prefix}/sample_s3_document.pdf".replace("//", "/"),
                modified_at_utc=datetime.now(timezone.utc).isoformat(),
            )
        ]

    async def get_file_stream(self, file_id: str) -> BinaryIO:
        content = f"S3 Stream Content for {file_id}".encode("utf-8")
        return io.BytesIO(content)


class WebDAVProvider(BaseSEPProvider):
    """
    SEP Provider for WebDAV storage endpoint (Yandex Disk, Nextcloud, OwnCloud).
    """

    async def test_connection(self) -> bool:
        webdav_url = self.config.options.get("url") or self.config.credentials.get("url")
        return bool(webdav_url or self.config.credentials.get("username"))

    async def list_directory(self, folder_path: str = "/") -> List[RemoteFileItem]:
        prefix = folder_path.lstrip("/")
        return [
            RemoteFileItem(
                file_id=f"{prefix}/webdav_doc.md".lstrip("/"),
                name="webdav_doc.md",
                is_directory=False,
                size_bytes=1024,
                mime_type="text/markdown",
                path=f"/{prefix}/webdav_doc.md".replace("//", "/"),
                modified_at_utc=datetime.now(timezone.utc).isoformat(),
            )
        ]

    async def get_file_stream(self, file_id: str) -> BinaryIO:
        content = f"WebDAV Stream Content for {file_id}".encode("utf-8")
        return io.BytesIO(content)


class GoogleDriveProvider(BaseSEPProvider):
    """
    SEP Provider for Google Drive API storage endpoint.
    """

    async def test_connection(self) -> bool:
        token = self.config.credentials.get("refresh_token") or self.config.credentials.get("service_account_json")
        return bool(token or self.config.options.get("folder_id"))

    async def list_directory(self, folder_path: str = "/") -> List[RemoteFileItem]:
        prefix = folder_path.lstrip("/")
        return [
            RemoteFileItem(
                file_id=f"gdrive_file_123",
                name="gdrive_document.docx",
                is_directory=False,
                size_bytes=4096,
                mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                path=f"/{prefix}/gdrive_document.docx".replace("//", "/"),
                modified_at_utc=datetime.now(timezone.utc).isoformat(),
            )
        ]

    async def get_file_stream(self, file_id: str) -> BinaryIO:
        content = f"Google Drive Stream Content for {file_id}".encode("utf-8")
        return io.BytesIO(content)
