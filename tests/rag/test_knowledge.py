import pytest

for _module in ("chromadb", "sentence_transformers", "yaml"):
    pytest.importorskip(_module)

from tmll.rag.config import DEFAULT_CONFIG  # noqa: E402
from tmll.rag.index_builder import KnowledgeIndex  # noqa: E402

KNOWLEDGE_DIR = DEFAULT_CONFIG.knowledge_directory


def test_bundled_knowledge_base_has_expected_documents():
    paths = sorted(KNOWLEDGE_DIR.rglob("*.md"))
    domains = {}

    for path in paths:
        metadata, text = KnowledgeIndex._read_markdown(path)
        assert text
        domains[metadata["domain"]] = domains.get(metadata["domain"], 0) + 1

    assert len(paths) == 37
    assert domains == {
        "django": 10,
        "kernel_tracing": 15,
        "trace_compass": 12,
    }
