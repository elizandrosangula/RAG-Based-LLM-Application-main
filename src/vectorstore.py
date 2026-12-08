"""Vector store (dissertation Sections 4.4 stage 3-4, 5.1.2, 5.2.3, 5.3.1).

C4 L3 components "Vector Store Client" and "Embedding Client".

- Persistent ChromaDB (HNSW, cosine) with **telemetry disabled**, so no usage
  data leaves the machine (RNF-03). The HNSW search breadth is set explicitly
  (``hnsw:search_ef``), so the top-k equals the exact cosine top-k in practice.
- Embeddings computed locally by ``nomic-embed-text`` through Ollama, with
  explicit timeouts and errors (the stock Chroma function silently drops failed
  embeddings).
- Idempotent ingestion (RF-ING05): chunks of the same document — same
  normalised file name *or* same SHA-256 — are replaced, never duplicated.
- Metadata filters (``where``) on doc_type / language / version (RF-RET03).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import chromadb
import httpx
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings

from src import config
from src.ingestion import IngestionResult

SOURCE_PREFIX_TEMPLATE = "Document: {source_file} Page: {page} "


class EmbeddingError(RuntimeError):
    """Raised when local embeddings cannot be computed (Ollama down, model missing...)."""


class OllamaEmbeddingClient(EmbeddingFunction[Documents]):
    """Chroma embedding function backed by the local Ollama ``/api/embeddings`` endpoint.

    With ``use_task_prefixes=True`` the nomic-embed-text task prefixes are added
    *only to the text sent to the model* ("search_document: " for chunks,
    "search_query: " for questions); the text stored in ChromaDB stays clean.
    Use :meth:`embed_documents` / :meth:`embed_query` (as :func:`upsert_document`
    and :func:`query` do when given an ``embedder``) so each side gets its prefix.
    """

    def __init__(
        self,
        model_name: str = config.EMBEDDING_MODEL,
        url: str = config.OLLAMA_EMBEDDINGS_URL,
        timeout: float = config.OLLAMA_TIMEOUT_S,
        use_task_prefixes: bool = config.USE_TASK_PREFIXES,
    ) -> None:
        self.model_name = model_name
        self.url = url
        self.use_task_prefixes = use_task_prefixes
        self._client = httpx.Client(timeout=timeout)

    def embed_documents(self, texts: list[str]) -> Embeddings:
        prefix = config.NOMIC_DOCUMENT_PREFIX if self.use_task_prefixes else ""
        return self._embed([prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        prefix = config.NOMIC_QUERY_PREFIX if self.use_task_prefixes else ""
        return self._embed([prefix + text])[0]

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 - Chroma signature
        # Chroma's implicit path (documents=/query_texts= without vectors) treats
        # every input as a document.
        texts = [input] if isinstance(input, str) else list(input)
        return self.embed_documents(texts)

    def _embed(self, texts: list[str]) -> Embeddings:
        embeddings: Embeddings = []
        for text in texts:
            try:
                response = self._client.post(self.url, json={"model": self.model_name, "prompt": text})
            except httpx.HTTPError as exc:
                raise EmbeddingError(
                    f"Could not reach Ollama at {self.url}. Is the Ollama server running? ({exc})"
                ) from exc
            if response.status_code == 404:
                raise EmbeddingError(
                    f"Embedding model '{self.model_name}' is not available in Ollama. "
                    f"Run: ollama pull {self.model_name}"
                )
            if response.status_code != 200:
                raise EmbeddingError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")
            vector = response.json().get("embedding")
            if vector is None or len(vector) == 0:
                raise EmbeddingError(
                    f"Ollama returned an empty embedding for model '{self.model_name}'. "
                    f"Run: ollama pull {self.model_name}"
                )
            embeddings.append(vector)
        return embeddings


# --------------------------------------------------------------------------- #
# Client / collection                                                         #
# --------------------------------------------------------------------------- #
def get_client(path: str | Path = config.VECTOR_DB_PATH) -> ClientAPI:
    """Persistent ChromaDB client (SQLite backend) with anonymised telemetry disabled.

    With ``anonymized_telemetry=False`` Chroma sets ``posthog.disabled = True``, so no
    event is sent. Recent posthog releases changed ``capture()``'s signature, which makes
    Chroma 0.5 log a harmless "Failed to send telemetry event" error; it is silenced here.
    """
    logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)
    return chromadb.PersistentClient(
        path=str(path),
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def get_collection(
    client: ClientAPI,
    name: str = config.COLLECTION_NAME,
    embedding_function: EmbeddingFunction | None = None,
) -> Collection:
    """Open the collection, creating it with the configured HNSW parameters if needed.

    ChromaDB fixes the HNSW parameters when a collection is created: the metadata
    given here is ignored for an existing collection (see :func:`index_problems`).
    """
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedding_function or OllamaEmbeddingClient(),
        metadata={
            "hnsw:space": config.HNSW_SPACE,
            "hnsw:search_ef": config.HNSW_SEARCH_EF,
            "hnsw:construction_ef": config.HNSW_CONSTRUCTION_EF,
        },
    )


def clear_collection(
    client: ClientAPI,
    name: str = config.COLLECTION_NAME,
    embedding_function: EmbeddingFunction | None = None,
) -> Collection:
    """Delete every chunk of the collection (drops and recreates it)."""
    existing = {c if isinstance(c, str) else c.name for c in client.list_collections()}
    if name in existing:
        client.delete_collection(name)
    return get_collection(client, name, embedding_function)


def index_problems(collection: Collection, use_task_prefixes: bool = config.USE_TASK_PREFIXES) -> list[str]:
    """Reasons why a non-empty index must be cleared and rebuilt (empty list = up to date).

    - HNSW search breadth missing or below ``config.HNSW_SEARCH_EF``: the index was
      created by an earlier version and its vector search is approximate.
    - Chunks embedded with a different task-prefix setting than the questions will
      be: vectors computed with and without prefixes must not be mixed.
    """
    if collection.count() == 0:
        return []
    problems = []
    search_ef = (collection.metadata or {}).get("hnsw:search_ef")
    if search_ef is None or search_ef < config.HNSW_SEARCH_EF:
        current = "ChromaDB's default (10)" if search_ef is None else search_ef
        problems.append(
            f"the index was created with HNSW search_ef = {current}, below {config.HNSW_SEARCH_EF}: "
            "the vector search may miss relevant chunks"
        )
    metadatas = collection.get(include=["metadatas"])["metadatas"]
    if any((md or {}).get("task_prefixes") != use_task_prefixes for md in metadatas):
        problems.append(
            "some chunks were embedded " + ("without" if use_task_prefixes else "with")
            + " nomic task prefixes, unlike the questions"
        )
    return problems


# --------------------------------------------------------------------------- #
# Ingestion                                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class UpsertReport:
    source_file: str
    status: str  # "added" | "replaced" | "unchanged"
    chunks_added: int = 0
    chunks_removed: int = 0


def chunk_id(source_file: str, page: int, index: int) -> str:
    """Deterministic chunk ID ``{file}_page_{N}_{idx}`` (dissertation Section 4.4)."""
    return f"{source_file}_page_{page}_{index}"


def _index_signature(metadata: dict[str, Any]) -> tuple:
    keys = (
        "source_file", "file_hash", "chunk_size", "chunk_overlap", "chunking_strategy",
        "preserve_ids", "doc_type", "language", "version", "task_prefixes",
    )
    return tuple(metadata.get(k) for k in keys)


def _uses_prefixes(embedder: Any | None) -> bool:
    return bool(getattr(embedder, "use_task_prefixes", False))


def _batched(items: list, size: int) -> Iterable[list]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def upsert_document(
    collection: Collection,
    result: IngestionResult,
    *,
    embedder: Any | None = None,
    force: bool = False,
    batch_size: int = 128,
) -> UpsertReport:
    """Index a processed document idempotently.

    - Same name/hash and same parameters/metadata -> ``unchanged`` (no re-embedding).
    - Otherwise the new chunks are upserted first and only then the stale chunks
      of the previous version are removed, so a failure while embedding never
      leaves the document missing from the index.
    - With an ``embedder`` (e.g. :class:`OllamaEmbeddingClient`) the vectors are
      computed explicitly with ``embed_documents`` (task prefixes when enabled);
      otherwise the collection's embedding function is used.
    """
    if not result.chunks:
        raise ValueError(f"'{result.file_name}' produced no text chunks (scanned PDF without OCR?).")

    prefixes = _uses_prefixes(embedder)
    existing = collection.get(
        where={"$or": [{"source_file": result.source_file}, {"file_hash": result.file_hash}]},
        include=["metadatas"],
    )
    existing_ids: list[str] = existing["ids"]
    new_signature = _index_signature({**result.chunks[0].metadata, "task_prefixes": prefixes})
    if (
        existing_ids
        and not force
        and len(existing_ids) == len(result.chunks)
        and all(_index_signature(md) == new_signature for md in existing["metadatas"])
    ):
        return UpsertReport(result.source_file, "unchanged")

    ids, documents, metadatas = [], [], []
    for chunk in result.chunks:
        md = {**chunk.metadata, "task_prefixes": prefixes}
        ids.append(chunk_id(md["source_file"], md["page"], md["chunk_index"]))
        # Source prepending (Section 5.2.3): provenance is embedded in the vector.
        documents.append(SOURCE_PREFIX_TEMPLATE.format(**md) + chunk.page_content)
        metadatas.append(md)

    for batch in _batched(list(range(len(ids))), batch_size):
        batch_docs = [documents[i] for i in batch]
        collection.upsert(
            ids=[ids[i] for i in batch],
            documents=batch_docs,
            metadatas=[metadatas[i] for i in batch],
            embeddings=embedder.embed_documents(batch_docs) if embedder is not None else None,
        )

    new_ids = set(ids)
    stale = [i for i in existing_ids if i not in new_ids]
    if stale:
        collection.delete(ids=stale)
    return UpsertReport(
        result.source_file,
        "replaced" if existing_ids else "added",
        chunks_added=len(ids),
        chunks_removed=len(stale),
    )


# --------------------------------------------------------------------------- #
# Retrieval                                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class RetrievedChunk:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    distance: float | None = None

    @property
    def similarity(self) -> float | None:
        """Cosine similarity (Chroma returns cosine *distance* = 1 - similarity)."""
        return None if self.distance is None else 1.0 - self.distance

    @property
    def source_file(self) -> str:
        return self.metadata.get("source_file") or self.id.split("_page_")[0]

    @property
    def page(self) -> int | str:
        return self.metadata.get("page", "?")

    @property
    def req_ids(self) -> list[str]:
        return [i for i in str(self.metadata.get("req_ids", "")).split(",") if i]

    @property
    def clean_text(self) -> str:
        return strip_source_prefix(self.text)


def strip_source_prefix(text: str) -> str:
    """Remove the ``Document: X Page: N`` prefix added for source prepending."""
    if text.startswith("Document: ") and " Page: " in text[:300]:
        after = text.split(" Page: ", 1)[1]
        parts = after.split(" ", 1)
        if parts and parts[0].isdigit():
            return parts[1] if len(parts) > 1 else ""
    return text


def build_where_filter(
    doc_type: str | None = None,
    language: str | None = None,
    version: str | None = None,
) -> dict | None:
    """Translate UI filters into a Chroma ``where`` clause ("All"/None = no filter)."""
    conditions = [
        {key: value}
        for key, value in (("doc_type", doc_type), ("language", language), ("version", version))
        if value and value != config.FILTER_ALL
    ]
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def query(
    collection: Collection,
    question: str,
    top_k: int = config.EMBEDDING_TOP_K,
    where: dict | None = None,
    embedder: Any | None = None,
) -> list[RetrievedChunk]:
    """Cosine-similarity search returning the ``top_k`` closest chunks (RF-RET02).

    With an ``embedder`` the question vector is computed with ``embed_query``
    (``search_query:`` prefix when task prefixes are enabled).
    """
    if not question.strip():
        return []
    total = collection.count()
    if total == 0:
        return []
    if where is not None:
        matching = len(collection.get(where=where, include=[])["ids"])
        if matching == 0:
            return []
        total = matching
    vector_args: dict[str, Any] = (
        {"query_embeddings": [embedder.embed_query(question)]} if embedder is not None else {"query_texts": [question]}
    )
    result = collection.query(
        **vector_args,
        n_results=max(1, min(top_k, total)),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    return [
        RetrievedChunk(id=cid, text=doc, metadata=md or {}, distance=dist)
        for cid, doc, md, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


# --------------------------------------------------------------------------- #
# Knowledge-base management                                                   #
# --------------------------------------------------------------------------- #
@dataclass
class IndexedDocument:
    source_file: str
    file_name: str
    n_chunks: int
    doc_type: str | None
    language: str | None
    version: str | None
    indexed_at: str | None
    file_hash: str | None
    chunking_strategy: str | None
    chunk_size: int | None
    chunk_overlap: int | None


def _group_by_document(collection: Collection) -> dict[str, list[tuple[str, dict]]]:
    data = collection.get(include=["metadatas"])
    groups: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for cid, md in zip(data["ids"], data["metadatas"]):
        md = md or {}
        key = md.get("source_file") or cid.split("_page_")[0]
        groups[key].append((cid, md))
    return groups


def list_documents(collection: Collection) -> list[IndexedDocument]:
    """Indexed documents with chunk counts and the real date of their last indexing."""
    documents = []
    for key, items in _group_by_document(collection).items():
        metas = [md for _, md in items]
        indexed = sorted(md["indexed_at"] for md in metas if md.get("indexed_at"))
        first = metas[0]
        documents.append(
            IndexedDocument(
                source_file=key,
                file_name=first.get("file_name") or key,
                n_chunks=len(items),
                doc_type=first.get("doc_type"),
                language=first.get("language"),
                version=first.get("version"),
                indexed_at=indexed[-1] if indexed else None,
                file_hash=first.get("file_hash"),
                chunking_strategy=first.get("chunking_strategy"),
                chunk_size=first.get("chunk_size"),
                chunk_overlap=first.get("chunk_overlap"),
            )
        )
    documents.sort(key=lambda d: (d.indexed_at is not None, d.indexed_at or "", d.source_file), reverse=True)
    return documents


def delete_document(collection: Collection, source_file: str) -> int:
    """Remove every chunk of one document. Returns the number of chunks deleted."""
    ids = [cid for cid, _ in _group_by_document(collection).get(source_file, [])]
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def get_stats(collection: Collection) -> dict[str, Any]:
    documents = list_documents(collection)
    dates = [d.indexed_at for d in documents if d.indexed_at]
    return {
        "n_documents": len(documents),
        "n_chunks": sum(d.n_chunks for d in documents),
        "last_indexed_at": max(dates) if dates else None,
    }
