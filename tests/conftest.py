"""Shared test fixtures.

Tests never touch Ollama, the network or the main ``data-rag-chroma`` store:
embeddings are deterministic bag-of-words vectors and every test gets its own
temporary ChromaDB directory.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ["RAG_AUTO_START_OLLAMA"] = "0"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

from src import ingestion, vectorstore  # noqa: E402

DIM = 64


class FakeEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic hashed bag-of-words embeddings (similar texts -> similar vectors)."""

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        vectors = []
        for text in input:
            vec = [0.0] * DIM
            for token in re.findall(r"\w+", text.lower()):
                bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM
                vec[bucket] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FakeCrossEncoder:
    """Scores a pair by keyword overlap: +4 per shared word, -6 if nothing is shared."""

    def predict(self, pairs, **kwargs):
        scores = []
        for question, text in pairs:
            q = {w for w in re.findall(r"\w+", question.lower()) if len(w) > 3}
            t = set(re.findall(r"\w+", text.lower()))
            shared = len(q & t)
            scores.append(4.0 * shared - 6.0 if shared else -6.0)
        return scores


@pytest.fixture
def chroma_client(tmp_path):
    return vectorstore.get_client(tmp_path / "chroma")


@pytest.fixture
def collection(chroma_client):
    return vectorstore.get_collection(chroma_client, name="test", embedding_function=FakeEmbeddingFunction())


@pytest.fixture
def fake_cross_encoder():
    return FakeCrossEncoder()


def make_result(
    file_name: str,
    pages: list[str],
    *,
    content_key: str | None = None,
    **options,
) -> ingestion.IngestionResult:
    """Build an IngestionResult from page strings (no PDF parsing needed)."""
    docs = [Document(page_content=text, metadata={"page": i}) for i, text in enumerate(pages)]
    file_hash = hashlib.sha256((content_key or "\n".join(pages)).encode()).hexdigest()
    return ingestion.build_chunks(docs, file_name=file_name, file_hash=file_hash, **options)
