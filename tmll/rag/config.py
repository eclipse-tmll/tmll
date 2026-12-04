from dataclasses import dataclass
from pathlib import Path


_PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class RAGConfig:
    knowledge_directory: Path = _PACKAGE_DIR / "knowledge"
    storage_directory: Path = _PACKAGE_DIR / "storage"
    collection_name: str = "tmll_knowledge"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    default_result_limit: int = 6


DEFAULT_CONFIG = RAGConfig()
