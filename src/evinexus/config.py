"""Models and storage for one stage of a memory application."""

from dataclasses import dataclass, field
from pathlib import Path
import os


@dataclass
class Endpoint:
    provider: str
    model: str
    api_key: str = field(repr=False)
    base_url: str
    max_tokens: int = 2000
    temperature: float = 0.1
    additional_params: dict = field(default_factory=dict)


@dataclass
class Config:
    llm_config: Endpoint
    embedding_config: Endpoint
    cache_dir: str
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str = field(repr=False)
    neo4j_database: str = "neo4j"
    strict_api_errors: bool = True
    api_timeout: float = 75
    max_retries: int = 5
    base_delay: float = 2
    content_filter_retries: int = 3
    content_filter_fallback: bool = True
    embedding_batch_size: int = 100
    fragment_max_length: int = 6000
    llm_split_on_session_change: bool = True
    usage_ledger: object = None

    @property
    def llm_provider(self):
        return self.llm_config.provider

    @classmethod
    def for_stage(cls, stage, root):
        from .infrastructure.usage_ledger import UsageLedger

        defaults = {
            "build": ("deepseek", "deepseek-flash"),
            "answer": ("openai", "gpt-4.1-mini"),
            "judge": ("openai", "gpt-4o-mini"),
        }
        provider, model = defaults[stage]
        provider = os.getenv(f"EVINEXUS_{stage.upper()}_PROVIDER", provider)
        if provider not in ("deepseek", "openai"):
            raise ValueError(f"Unknown provider {provider!r} for {stage}")
        model = os.getenv(f"EVINEXUS_{stage.upper()}_MODEL", model)

        def endpoint(name, model):
            key = os.environ.get(f"{name.upper()}_API_KEY")
            if not key:
                raise ValueError(f"Missing {name.upper()}_API_KEY")
            urls = {"openai": "https://api.openai.com/v1", "deepseek": "https://api.deepseek.com"}
            return Endpoint(name, model, key, os.getenv(f"{name.upper()}_BASE_URL") or urls[name])

        chat = endpoint(provider, model)
        if stage == "build":
            chat.max_tokens = 16384
            chat.additional_params["response_format"] = {"type": "json_object"}
        if provider == "deepseek":
            chat.additional_params["extra_body"] = {"thinking": {"type": "disabled"}}
        embedding = endpoint("openai", "text-embedding-3-small")
        embedding.additional_params["dimensions"] = 1536
        return cls(
            chat,
            embedding,
            str(Path(root) / "cache"),
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            os.getenv("NEO4J_USERNAME", "neo4j"),
            os.getenv("NEO4J_PASSWORD", ""),
            os.getenv("NEO4J_DATABASE", "neo4j"),
            usage_ledger=UsageLedger(),
        )
