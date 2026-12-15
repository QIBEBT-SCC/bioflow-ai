import secrets
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

import tomli_w
from loguru import logger
from pydantic import (
    AmqpDsn,
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    PostgresDsn,
    RedisDsn,
    SecretStr,
    model_validator,
)
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict, TomlConfigSettingsSource


class BaseSectionConfig(BaseModel):
    model_config = ConfigDict(
        alias_generator=lambda field_name: field_name.lower(),
        populate_by_name=True,
        extra='ignore',
    )


class SecurityConfig(BaseSectionConfig):
    SECRET_KEY: SecretStr = Field(default_factory=lambda: SecretStr(secrets.token_urlsafe(32)))
    SESSION_IDLE_TIMEOUT_HOURS: int = Field(default=24, gt=0)
    SESSION_ABSOLUTE_TIMEOUT_DAYS: int = Field(default=7, gt=0)
    LOGIN_MAX_FAILURES: int = Field(default=10, gt=0)
    LOGIN_FAILURE_WINDOW_MINUTES: int = Field(default=15, gt=0)
    USER_CACHE_TTL_SECONDS: int = Field(default=300, gt=0)
    COOKIE_SECURE: bool = False
    COOKIE_DOMAIN: str | None = None
    COOKIE_SAMESITE: Literal['lax', 'strict', 'none'] = 'lax'

    @model_validator(mode='after')
    def validate_cookie_transport(self) -> 'SecurityConfig':
        """Require encrypted transport for cross-site cookies."""
        if self.COOKIE_SAMESITE == 'none' and not self.COOKIE_SECURE:
            err_msg = 'SameSite=None cookies require cookie_secure=true'
            raise ValueError(err_msg)
        return self


class LogConfig(BaseSectionConfig):
    LEVEL: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = 'INFO'
    FASTAPI_LEVEL: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = 'INFO'
    CELERY_LEVEL: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = 'INFO'
    BOTO3_LEVEL: Literal['DEBUG', 'INFO', 'WARNING', 'ERROR'] = 'INFO'
    ERROR_LEVEL: Literal['ERROR'] = 'ERROR'
    LOG_RETENTION: str = '1 week'
    LOG_ROTATION: str = '10 MB'


class TraceConfig(BaseSectionConfig):
    """Local agent trajectory persistence settings."""

    ENABLED: bool = False


class NetworkConfig(BaseSectionConfig):
    HOST: str = '0.0.0.0'  # noqa: S104 - the containerized Web UI reaches the host API through host-gateway.
    PORT: int = 8000
    CORS_ORIGINS: list[str] = ['http://localhost:3000']
    PROXY_TYPE: Literal['http', 'socks5'] = 'http'
    PROXY_HOST: str = 'localhost'
    PROXY_PORT: int = 7890
    USE_PROXY: bool = False

    def get_proxy_url(self) -> str:
        """返回代理链接."""
        return f'{self.PROXY_TYPE}://{self.PROXY_HOST}:{self.PROXY_PORT}'


class DatabaseConfig(BaseSectionConfig):
    DB_URL: PostgresDsn = PostgresDsn('postgresql+psycopg://bioflow_ai:123456@127.0.0.1:5432/bioflow_ai')
    CHECKPOINT_URL: PostgresDsn = PostgresDsn('postgresql://bioflow_ai:123456@127.0.0.1:5432/langchain')
    CELERY_BROKER: AmqpDsn = AmqpDsn('amqp://bioflow_ai:123456@localhost:5672//')
    CELERY_BACKEND: RedisDsn = RedisDsn('redis://localhost:6379/1')


class CacheConfig(BaseSectionConfig):
    MONITOR_CACHE: RedisDsn = RedisDsn('redis://localhost:6379/2')
    API_CACHE: RedisDsn = RedisDsn('redis://localhost:6379/2')
    NOTIFICATION_CACHE: RedisDsn = RedisDsn('redis://localhost:6379/2')
    CATALOG_GENERATION_KEY_PREFIX: str = 'bioflow:catalog-generation'
    CATALOG_GENERATION_LOCK_TIMEOUT_SECONDS: int = 900
    CATALOG_GENERATION_LOCK_RENEW_INTERVAL_SECONDS: int = 300


class S3StorageConfig(BaseSectionConfig):
    ENDPOINT: str = 'http://localhost:9000'
    REGION: str = 'us-east-1'
    BUCKET: str = 'bioflow-ai'
    ACCESS_KEY: SecretStr = SecretStr('minioadmin')
    SECRET_KEY: SecretStr = SecretStr('minioadmin')
    USE_SSL: bool = True
    PRESIGN_EXPIRE: int = 3600  # 秒


class StorageConfig(BaseSectionConfig):
    STORAGE_PATH: str = './storage'
    GENOME_PATH: str = './storage/genome'
    BIO_DB_PATH: str = './storage/bio_dbs'
    TEST_DATA_PATH: str = './testdata'
    s3: S3StorageConfig = S3StorageConfig()


class PersistenceConfig(BaseSectionConfig):
    database: DatabaseConfig = DatabaseConfig()
    cache: CacheConfig = CacheConfig()
    storage: StorageConfig = StorageConfig()


def _normalize_registry(registry: str) -> str:
    value = registry.strip().lower()
    for prefix in ('https://', 'http://'):
        if value.startswith(prefix):
            value = value.removeprefix(prefix)
            break
    value = value.split('/', maxsplit=1)[0]
    if value in {'index.docker.io', 'registry-1.docker.io', 'hub.docker.com'}:
        return 'docker.io'
    return value


class ContainerLoginConfig(BaseSectionConfig):
    """Credentials for a container image registry."""

    REGISTRY: str = Field(min_length=1)
    USERNAME: str = ''
    PASSWORD: SecretStr = SecretStr('')

    @property
    def has_credentials(self) -> bool:
        """Return True when both username and password are non-empty."""
        return bool(self.USERNAME.strip() and self.PASSWORD.get_secret_value())


class ContainerConfig(BaseSectionConfig):
    ENGINE: Literal['docker', 'podman'] = 'docker'
    ENABLE_GPU: bool = False
    GPU_DEVICES: str = 'all'  # 'all' 或指定设备如 '0,1' 或 '0'
    LOGINS: list[ContainerLoginConfig] = Field(default_factory=list)

    def get_login(self, registry: str) -> ContainerLoginConfig | None:
        """Return the first configured login with credentials matching ``registry``."""
        target = _normalize_registry(registry)
        for login in self.LOGINS:
            if _normalize_registry(login.REGISTRY) == target and login.has_credentials:
                return login
        return None

    def get_auth_config(self, registry: str) -> dict[str, str] | None:
        """Return a Docker/Podman ``auth_config`` dict for ``registry``, if configured."""
        login = self.get_login(registry)
        if login is None:
            return None
        return {
            'username': login.USERNAME,
            'password': login.PASSWORD.get_secret_value(),
        }


class CodingConfig(BaseSectionConfig):
    """Package mirrors and temporary coding conversation limits."""

    PYTHON_INDEX_URL: AnyHttpUrl = AnyHttpUrl('https://pypi.org/simple')
    CRAN_REPOSITORY: AnyHttpUrl = AnyHttpUrl('https://cloud.r-project.org')
    SESSION_TTL_SECONDS: int = Field(default=1800, ge=60)
    TURN_TIMEOUT_SECONDS: int = Field(default=900, ge=10)
    WORKER_STALE_SECONDS: int = Field(default=60, ge=10)


class ExecutionWorkerConfig(BaseSectionConfig):
    """Concurrency, scheduling, and heartbeat limits for workflow/resource execution workers."""

    CONCURRENCY: int = Field(default=4, ge=1)
    # Seconds without a worker heartbeat before a running node is marked failed; workers beat every 30 seconds.
    HEARTBEAT_TIMEOUT: int = Field(default=300, ge=90)
    # Maximum active child runs per ForEach node. Applied by the workflow dispatcher in the API process.
    MAX_PARALLEL_ITEMS: int = Field(default=4, ge=1)


class AgentShellConfig(BaseSectionConfig):
    """Timeout limits (in seconds) for agent container `shell` tools."""

    MIN_TIMEOUT: int = Field(default=10, ge=1)
    INSPECTION_DEFAULT_TIMEOUT: int = Field(default=30, ge=1)
    INSPECTION_MAX_TIMEOUT: int = Field(default=300, ge=1)
    CODING_DEFAULT_TIMEOUT: int = Field(default=45, ge=1)
    CODING_MAX_TIMEOUT: int = Field(default=600, ge=1)
    TRIAL_DEFAULT_TIMEOUT: int = Field(default=60, ge=1)
    TRIAL_MAX_TIMEOUT: int = Field(default=1800, ge=1)
    DOWNLOAD_STALL_TIMEOUT: int = Field(default=90, ge=10)
    DOWNLOAD_NO_WRITE_TIMEOUT: int = Field(default=600, ge=30)

    @model_validator(mode='after')
    def validate_timeout_bounds(self) -> 'AgentShellConfig':
        """Ensure min <= default <= max for every agent command timeout tier."""
        tiers = (
            ('inspection', self.INSPECTION_DEFAULT_TIMEOUT, self.INSPECTION_MAX_TIMEOUT),
            ('coding', self.CODING_DEFAULT_TIMEOUT, self.CODING_MAX_TIMEOUT),
            ('trial', self.TRIAL_DEFAULT_TIMEOUT, self.TRIAL_MAX_TIMEOUT),
        )
        for name, default, maximum in tiers:
            if default < self.MIN_TIMEOUT:
                msg = f'{name}_default_timeout ({default}) must be >= min_timeout ({self.MIN_TIMEOUT})'
                raise ValueError(msg)
            if maximum < default:
                msg = f'{name}_max_timeout ({maximum}) must be >= {name}_default_timeout ({default})'
                raise ValueError(msg)
        if self.DOWNLOAD_NO_WRITE_TIMEOUT < self.DOWNLOAD_STALL_TIMEOUT:
            msg = (
                f'download_no_write_timeout ({self.DOWNLOAD_NO_WRITE_TIMEOUT}) '
                f'must be >= download_stall_timeout ({self.DOWNLOAD_STALL_TIMEOUT})'
            )
            raise ValueError(msg)
        return self


class AgentWorkerConfig(BaseSectionConfig):
    """Concurrency, shell timeout, and heartbeat limits for LangGraph agent workers."""

    CONCURRENCY: int = Field(default=4, ge=1)
    # Seconds without a worker heartbeat before a running agent run is marked failed; workers beat every 10 seconds.
    HEARTBEAT_TIMEOUT: int = Field(default=180, ge=60)
    shell: AgentShellConfig = AgentShellConfig()


class WorkerConfig(BaseSectionConfig):
    """Worker concurrency, scheduling, and heartbeat settings."""

    execution: ExecutionWorkerConfig = ExecutionWorkerConfig()
    agent: AgentWorkerConfig = AgentWorkerConfig()


class MinerUConfig(BaseSectionConfig):
    API_URL: str = 'https://api.mineru.app'
    API_KEY: SecretStr = SecretStr('')
    TIMEOUT: int = 600  # 秒


class OpenMinerUConfig(BaseSectionConfig):
    API_URL: str = 'http://localhost:8000'
    TIMEOUT: int = 600  # 秒


class PDFParserConfig(BaseSectionConfig):
    ENGINE: Literal['mineru', 'doc2x', 'grobid', 'open_mineru', 'local'] = 'local'
    BATCH_SIZE: int = 5
    SIMILARITY_THRESHOLD: float = Field(default=0.5, ge=-1, le=1)

    mineru: MinerUConfig = MinerUConfig()
    open_mineru: OpenMinerUConfig = OpenMinerUConfig()


class KnowledgeBaseConfig(BaseSectionConfig):
    MILVUS_URL: str = 'http://localhost:19530'

    EMBEDDING_MODEL: str = 'Qwen/Qwen3-Embedding-4B'
    BASE_URL: str = 'https://api.siliconflow.cn/v1/'
    API_KEY: SecretStr = SecretStr('')
    TIMEOUT: float = 60


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        toml_file='config.toml',
        alias_generator=lambda field_name: field_name.lower(),
        populate_by_name=True,
        env_nested_delimiter='__',
        extra='ignore',
    )

    security: SecurityConfig = Field(default_factory=SecurityConfig)
    logger: LogConfig = LogConfig()
    trace: TraceConfig = TraceConfig()
    network: NetworkConfig = NetworkConfig()
    persistent: PersistenceConfig = PersistenceConfig()
    container: ContainerConfig = ContainerConfig()
    coding: CodingConfig = CodingConfig()
    worker: WorkerConfig = WorkerConfig()
    knowledge_base: KnowledgeBaseConfig = KnowledgeBaseConfig()
    pdf_parser: PDFParserConfig = PDFParserConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """环境变量最高优先, 其次 toml, 最后初始化参数."""
        return (
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
            file_secret_settings,
            init_settings,
        )

    @classmethod
    def create_defaults(cls) -> Self:
        """Build a fresh Settings instance from code defaults without reading config.toml or env."""
        values = {}
        for name, field in cls.model_fields.items():
            default = field.get_default(call_default_factory=True)
            if isinstance(default, BaseModel):
                default = default.model_copy(deep=True)
            values[name] = default
        return cls.model_construct(**values)

    def save_to_file(self, file_path: str) -> None:
        """将当前配置保存到TOML文件."""
        config_dict = self.model_dump(by_alias=True, mode='json', exclude_none=True)

        with Path(file_path).open('wb') as f:
            tomli_w.dump(config_dict, f)

        logger.info(f'配置已保存到 {file_path}')


@lru_cache
def get_settings() -> Settings:
    """全局配置对象."""
    config_path = Path('config.toml')
    if not config_path.exists():
        logger.warning(
            f'The configuration file "{config_path}" does not exist. Run `uv run bioflow-ai auto-init` to generate it.'
        )
        sys.exit(-1)

    return Settings()
