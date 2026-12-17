"""Settings, read from environment variables so nothing secret or account-specific lives in code."""
import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DOCQA_DATA_DIR", "data")))
    embedder: str = field(default_factory=lambda: os.environ.get("DOCQA_EMBEDDER", "lsa"))         # lsa | titan
    aws_region: str = field(default_factory=lambda: os.environ.get("AWS_REGION", "us-east-1"))
    titan_model_id: str = field(default_factory=lambda: os.environ.get("TITAN_MODEL_ID", "amazon.titan-embed-text-v2:0"))
    titan_dimensions: int = field(default_factory=lambda: int(os.environ.get("TITAN_DIMENSIONS", "512")))
    llm_model_id: str = field(default_factory=lambda: os.environ.get("BEDROCK_MODEL_ID", ""))
    sec_user_agent: str = field(default_factory=lambda: os.environ.get("SEC_USER_AGENT", ""))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def docs_path(self) -> Path:
        return self.data_dir / "docs.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / f"index_{self.embedder}"


def get_settings() -> Settings:
    return Settings()
