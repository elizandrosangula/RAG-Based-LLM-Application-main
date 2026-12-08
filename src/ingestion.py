"""Document ingestion (dissertation Sections 4.4 and 5.2) — C4 L3 "Document Processor".

Stages implemented here: PDF loading (PyMuPDF) and chunking. Embedding and
indexing are performed by :mod:`src.vectorstore`.

Chunking strategies
-------------------
- ``recursive``        Strategy A: ``RecursiveCharacterTextSplitter`` (thesis default).
- ``recursive+ids``    Strategy A with identifier preservation (RF-ING07): the page
                       is segmented into paragraphs / list items and these units are
                       packed into chunks without ever cutting a unit that contains an
                       identifier such as ``[REQ042]`` or ``ENT_R3_05`` (as long as the
                       unit fits in ``chunk_size``). Identifier variants such as
                       ``[REQ 042]`` are normalised to ``[REQ042]`` so that the
                       identifier itself can never be split.
- ``delimiter``        Strategy B: pre-structured "AI-ready" files (name starts with
                       ``RAG``) are split on the ``$`` delimiter.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config

# --------------------------------------------------------------------------- #
# Identifiers                                                                 #
# --------------------------------------------------------------------------- #
# [REQ042], [REQ 042], [ REQ-042 ] ... (three digits, REQ001–REQ999)
REQ_PATTERN = re.compile(r"\[\s*REQ\s*[-_]?\s*(\d{3})\s*\]", re.IGNORECASE)
# ENT01, ENT_GP3, ENT_R3_05, ENT_Rx_04 — but not ENTIDADE / ENTREGÁVEIS
ENT_PATTERN = re.compile(r"\bENT(?:\d{2,3}|(?:_[A-Za-z0-9]+)+)\b")

# Line patterns that start a new paragraph-level unit. In the PyMuPDF output of
# the INPI documents, Word sub-bullets ("o") are usually printed alone on their
# own line with the item text on the next line; "•"/"▪" bullets precede the text.
_BULLET_GLYPHS = "•▪◦●■\\-–—"
_BULLET_ONLY = re.compile(rf"^[{_BULLET_GLYPHS}o]$")            # marker alone on its line
_GLYPH_BULLET = re.compile(rf"^[{_BULLET_GLYPHS}]\s")            # "• text", "- text"
_NUMBERED_ITEM = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*[.)]\s|[a-z]\)\s)")  # "1. ", "5.2) ", "a) "
_O_BULLET_INLINE = re.compile(r"^o\s+\S")                         # "o Marcas artesanais"
# "o " + text is only a sub-bullet after a real list signal; otherwise it is a
# wrapped sentence such as "... em que\no SISTEMA deve ..." and must not split.
_LIST_SIGNAL_ENDINGS = (":", ";", ".", "!", "?", "]")


_CAPITALISED_WORD = re.compile(r"^o\s+[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]")  # "o Logótipos", not "o SISTEMA"


def _starts_unit(line: str, previous: str, previous_is_item: bool = False) -> bool:
    """Does the (stripped) ``line`` begin a new paragraph / list item?

    ``previous_is_item`` tells whether the previous line itself opened a list
    item, so consecutive inline sub-bullets ("o Marcas", "o Logótipos") are
    split while wrapped sentences ("... pelo\\no SISTEMA ...") are not.
    """
    if _BULLET_ONLY.match(line) or _GLYPH_BULLET.match(line) or _NUMBERED_ITEM.match(line):
        return True
    if _O_BULLET_INLINE.match(line):
        if not previous or previous.endswith(_LIST_SIGNAL_ENDINGS) or _BULLET_ONLY.match(previous):
            return True
        return previous_is_item and bool(_CAPITALISED_WORD.match(line))
    return False


def normalize_identifiers(text: str) -> str:
    """Rewrite requirement identifiers to the canonical ``[REQnnn]`` form."""
    return REQ_PATTERN.sub(lambda m: f"[REQ{m.group(1)}]", text)


def extract_identifiers(text: str) -> list[str]:
    """Return the identifiers found in ``text`` (canonical form, order of appearance, no duplicates)."""
    found: list[tuple[int, str]] = [(m.start(), f"REQ{m.group(1)}") for m in REQ_PATTERN.finditer(text)]
    found += [(m.start(), m.group(0)) for m in ENT_PATTERN.finditer(text)]
    seen: set[str] = set()
    ordered: list[str] = []
    for _, ident in sorted(found):
        if ident not in seen:
            seen.add(ident)
            ordered.append(ident)
    return ordered


def contains_identifier(text: str) -> bool:
    return bool(REQ_PATTERN.search(text) or ENT_PATTERN.search(text))


# --------------------------------------------------------------------------- #
# Validation / helpers                                                        #
# --------------------------------------------------------------------------- #
def validate_chunk_params(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
        )


def compute_file_hash(data: bytes) -> str:
    """SHA-256 of the raw file bytes (content identity, independent of the file name)."""
    return hashlib.sha256(data).hexdigest()


def is_prepared_document(file_name: str) -> bool:
    """Pre-structured "AI-ready" documents are identified by the RAG file-name prefix."""
    return Path(file_name).name.startswith(config.PREPARED_DOC_PREFIX)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Loading                                                                     #
# --------------------------------------------------------------------------- #
def load_pdf_bytes(data: bytes) -> list[Document]:
    """Load a PDF given as bytes with PyMuPDFLoader (one Document per page).

    The temporary file is always removed, even if parsing fails.
    """
    fd, tmp_path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        return PyMuPDFLoader(tmp_path).load()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# Chunking                                                                    #
# --------------------------------------------------------------------------- #
def _recursive_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=config.CHUNK_SEPARATORS,
    )


def split_into_units(text: str) -> list[str]:
    """Segment page text into paragraph / list-item units.

    A new unit starts at a blank line or at a line that begins a list item or
    numbered paragraph. Continuation lines stay in the current unit, so an
    identifier written at the end of an item (e.g. "... framework. [REQ057]")
    stays with the item it belongs to.
    """
    units: list[str] = []
    current: list[str] = []
    previous = ""
    previous_is_item = False

    def flush() -> None:
        if current:
            unit = "\n".join(current).strip()
            if unit:
                units.append(unit)
            current.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            flush()
            previous, previous_is_item = "", False
            continue
        starts = _starts_unit(stripped, previous, previous_is_item)
        # A bullet printed alone on its line opens the unit; its text follows.
        if current and starts and not _BULLET_ONLY.match(previous):
            flush()
        current.append(line.rstrip())
        previous, previous_is_item = stripped, starts
    flush()
    return units


def _overlap_tail(text: str, overlap: int) -> str:
    """Last ``overlap`` characters of ``text``, starting at a word boundary."""
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text.strip()
    tail = text[-overlap:]
    if not text[-overlap - 1].isspace():
        cut = re.search(r"\s", tail)
        tail = tail[cut.end():] if cut else ""
    return tail.strip()


def _without_leading_overlap(previous: str, piece: str, max_overlap: int) -> str:
    """Remove from ``piece`` the prefix it shares with the end of ``previous`` (splitter overlap)."""
    limit = min(len(previous), len(piece), max_overlap)
    for size in range(limit, 0, -1):
        if previous.endswith(piece[:size]):
            return piece[size:]
    return piece


def _with_own_parts(pieces: list[str], chunk_overlap: int) -> list[tuple[str, str]]:
    """Pair consecutive splitter pieces with their text minus the overlap copied from the previous piece."""
    pieces = [p for p in pieces if p.strip()]
    return [
        (piece, piece if k == 0 else _without_leading_overlap(pieces[k - 1], piece, chunk_overlap))
        for k, piece in enumerate(pieces)
    ]


def _pack_units(text: str, chunk_size: int, chunk_overlap: int) -> list[tuple[str, str]]:
    """Pack units into chunks. Returns ``(chunk_text, own_text)`` pairs, where
    ``own_text`` excludes the overlap tail copied from the previous chunk."""
    validate_chunk_params(chunk_size, chunk_overlap)
    fallback = _recursive_splitter(chunk_size, chunk_overlap)
    text = normalize_identifiers(text)

    chunks: list[tuple[str, str]] = []
    tail: str = ""             # overlap carried into the current chunk (context only)
    own: list[str] = []        # units that belong to the current chunk
    current_len = 0

    def close_current() -> None:
        nonlocal tail, own, current_len
        if own:
            own_text = "\n".join(own)
            chunks.append(("\n".join([tail, own_text]) if tail else own_text, own_text))
        tail, own, current_len = "", [], 0

    def start_with_overlap(next_piece_len: int) -> None:
        nonlocal tail, current_len
        candidate = _overlap_tail(chunks[-1][0], chunk_overlap) if chunks else ""
        if candidate and len(candidate) + 1 + next_piece_len <= chunk_size:
            tail, current_len = candidate, len(candidate)

    for unit in split_into_units(text):
        if len(unit) > chunk_size:
            # Oversized unit: standard recursive split (identifiers are already
            # normalised, so they contain no separator and cannot be cut).
            close_current()
            chunks.extend(_with_own_parts(fallback.split_text(unit), chunk_overlap))
            continue
        occupied = bool(own or tail)
        added = len(unit) + (1 if occupied else 0)
        if own and current_len + added > chunk_size:
            close_current()
            start_with_overlap(len(unit))
            added = len(unit) + (1 if tail else 0)
        own.append(unit)
        current_len += added
    close_current()
    return chunks


def split_text_preserving_ids(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Chunk ``text`` without cutting identifiers or the units that contain them (RF-ING07)."""
    return [chunk for chunk, _ in _pack_units(text, chunk_size, chunk_overlap)]


def split_page_text(
    text: str,
    *,
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, list[str]]]:
    """Return ``(chunk_text, identifiers)`` pairs for one page.

    Identifiers are extracted only from the text that belongs to the chunk,
    never from the overlap copied from the previous chunk (so ``req_ids`` points
    to the chunk that really holds them).
    """
    if strategy == "recursive+ids":
        pairs = _pack_units(text, chunk_size, chunk_overlap)
    elif strategy == "delimiter":
        pieces = normalize_identifiers(text).split(config.PREPARED_DOC_DELIMITER)
        pairs = [(piece, piece) for piece in pieces]
    elif strategy == "recursive":
        pairs = _with_own_parts(_recursive_splitter(chunk_size, chunk_overlap).split_text(text), chunk_overlap)
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    return [
        (chunk.strip(), extract_identifiers(own))
        for chunk, own in pairs
        if chunk and chunk.strip()
    ]


# --------------------------------------------------------------------------- #
# Public API                                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class IngestionResult:
    source_file: str
    file_name: str
    file_hash: str
    strategy: str
    chunk_size: int
    chunk_overlap: int
    preserve_ids: bool
    n_pages: int
    chunks: list[Document] = field(default_factory=list)

    @property
    def identifiers(self) -> list[str]:
        ids: list[str] = []
        for chunk in self.chunks:
            ids.extend(i for i in chunk.metadata.get("req_ids", "").split(",") if i and i not in ids)
        return ids


def choose_strategy(file_name: str, preserve_ids: bool) -> str:
    if is_prepared_document(file_name):
        return "delimiter"
    return "recursive+ids" if preserve_ids else "recursive"


def build_chunks(
    pages: list[Document],
    *,
    file_name: str,
    file_hash: str,
    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
    preserve_ids: bool = True,
    doc_type: str = config.DEFAULT_DOC_TYPE,
    language: str = config.DEFAULT_LANGUAGE,
    version: str = config.DEFAULT_VERSION,
    indexed_at: str | None = None,
) -> IngestionResult:
    """Chunk already-loaded pages and enrich every chunk with metadata (RF-ING06)."""
    validate_chunk_params(chunk_size, chunk_overlap)
    strategy = choose_strategy(file_name, preserve_ids)
    source_file = config.normalize_filename(file_name)
    indexed_at = indexed_at or utc_now_iso()

    chunks: list[Document] = []
    for page_doc in pages:
        page_number = int(page_doc.metadata.get("page", 0)) + 1
        for text, identifiers in split_page_text(
            page_doc.page_content,
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ):
            metadata = {
                "source_file": source_file,
                "file_name": Path(file_name).name,
                "page": page_number,
                "total_pages": len(pages),
                "doc_type": doc_type,
                "language": language,
                "version": version,
                "file_hash": file_hash,
                "indexed_at": indexed_at,
                "req_ids": ",".join(identifiers),
                "chunk_index": len(chunks),
                "chunking_strategy": strategy,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "preserve_ids": preserve_ids,
            }
            chunks.append(Document(page_content=text, metadata=metadata))

    return IngestionResult(
        source_file=source_file,
        file_name=Path(file_name).name,
        file_hash=file_hash,
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        preserve_ids=preserve_ids,
        n_pages=len(pages),
        chunks=chunks,
    )


def process_pdf(data: bytes, file_name: str, **options) -> IngestionResult:
    """Load and chunk a PDF given as bytes (e.g. a Streamlit ``UploadedFile.getvalue()``)."""
    validate_chunk_params(
        options.get("chunk_size", config.DEFAULT_CHUNK_SIZE),
        options.get("chunk_overlap", config.DEFAULT_CHUNK_OVERLAP),
    )
    pages = load_pdf_bytes(data)
    return build_chunks(pages, file_name=file_name, file_hash=compute_file_hash(data), **options)


def process_pdf_path(path: str | Path, **options) -> IngestionResult:
    """Load and chunk a PDF from disk (used by the CLI tools and the evaluation)."""
    path = Path(path)
    return process_pdf(path.read_bytes(), path.name, **options)
