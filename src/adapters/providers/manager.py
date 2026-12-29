"""
SEP Manager Module for Knowledge Assembly Engine (KAE).

Manages registration, configuration, browsing, and document ingestion from
Storage Endpoint Providers (SEP) into KAE JobManager.

Guarantees:
- Strict typing (100% mypy --strict compatible)
- Standard library dependencies only
"""

from typing import Dict, List, Optional

from src.adapters.providers.base import (
    BaseSEPProvider,
    GoogleDriveProvider,
    LocalFSProvider,
    S3MinIOProvider,
    SEPConfig,
    SEPType,
    WebDAVProvider,
)
from src.jobs.manager import JobManager, JobRecord


class SEPManager:
    """
    Registry and orchestration manager for Storage Endpoint Providers.
    """

    def __init__(self) -> None:
        self._configs: Dict[str, SEPConfig] = {}
        self._providers: Dict[str, BaseSEPProvider] = {}

    def register_provider(self, config: SEPConfig) -> BaseSEPProvider:
        """
        Registers a new SEP provider configuration and instantiates its driver.
        """
        provider_class: type[BaseSEPProvider]

        if config.sep_type == SEPType.LOCAL_FS:
            provider_class = LocalFSProvider
        elif config.sep_type == SEPType.S3_MINIO:
            provider_class = S3MinIOProvider
        elif config.sep_type == SEPType.WEBDAV_GENERIC:
            provider_class = WebDAVProvider
        elif config.sep_type == SEPType.GOOGLE_DRIVE:
            provider_class = GoogleDriveProvider
        else:
            raise ValueError(f"Unsupported SEPType '{config.sep_type}'")

        provider = provider_class(config)
        self._configs[config.provider_id] = config
        self._providers[config.provider_id] = provider
        return provider

    def list_configured_providers(self) -> List[SEPConfig]:
        """
        Returns list of all configured SEP provider settings.
        """
        return list(self._configs.values())

    def get_provider(self, provider_id: str) -> BaseSEPProvider:
        """
        Retrieves active SEP provider instance by provider_id.
        """
        provider = self._providers.get(provider_id)
        if provider is None:
            raise KeyError(f"SEP Provider with ID '{provider_id}' not found")
        cfg = self._configs.get(provider_id)
        if cfg is not None and not cfg.is_active:
            raise PermissionError(f"SEP Provider '{provider_id}' is disabled")
        return provider

    async def import_file_to_kae(
        self,
        provider_id: str,
        file_id: str,
        job_manager: JobManager,
    ) -> JobRecord:
        """
        Streams file from provider and initializes processing Job in JobManager.
        """
        if not file_id or "\x00" in file_id or "?" in file_id or "#" in file_id:
            raise ValueError("Invalid SEP file_id")
        rel_parts = [p for p in file_id.replace("\\", "/").lstrip("/").split("/") if p]
        if not rel_parts or any(p == ".." for p in rel_parts):
            raise ValueError("Invalid SEP file_id")
        provider = self.get_provider(provider_id)
        
        # Verify file stream capability (raises error if missing/unreachable)
        stream = await provider.get_file_stream(file_id)
        try:
            source_uri = f"sep://{provider_id}/{'/'.join(rel_parts)}"
            job = job_manager.create_job(source_uri=source_uri)
            return job
        finally:
            stream.close()
