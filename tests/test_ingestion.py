import re
import tempfile
from datetime import datetime
from pathlib import Path

import fitz
import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config, ingestion
from tests.conftest import make_result

REQUIRED_METADATA = {
    "source_file", "file_name", "page", "doc_type", "language", "version",
    "file_hash", "indexed_at", "req_ids", "chunk_index", "chunking_strategy",
}

# Text shaped like the PyMuPDF output of the INPI Caderno de Encargos:
# bullet items wrapped over several lines, identifier at the end of the item
# after a full stop, no blank lines between items.
ITEMS = [
    (f"• Requisito número {n} relativo ao subsistema {n} do BackOffice: o fornecedor deve garantir a "
     f"compatibilidade \ncom a framework existente e manter a documentação técnica atualizada em cada "
     f"entrega \nda versão correspondente. [REQ{n:03d}] ")
    for n in range(41, 53)
]
CADERNO_LIKE_PAGE = "Ponto 4 - Requisitos técnicos \n" + "\n".join(ITEMS)


def _item_text(item: str) -> str:
    return " ".join(item.split())


def _chunks_containing_whole_item(chunks: list[str], item: str) -> bool:
    target = _item_text(item)
    return any(target in " ".join(chunk.split()) for chunk in chunks)


# --------------------------------------------------------------------------- #
# Identifiers                                                                 #
# --------------------------------------------------------------------------- #
def test_normalize_identifiers_variants():
    text = "ver [REQ 072], [ req-042 ] e [REQ_007] mas não [REQxxx]"
    assert ingestion.normalize_identifiers(text) == "ver [REQ072], [REQ042] e [REQ007] mas não [REQxxx]"


def test_extract_identifiers_order_dedup_and_false_positives():
    text = (
        "A ENTIDADE ADJUDICANTE aprova os ENTREGÁVEIS ENT01 e ENT_R3_05 [REQ057]. "
        "Ver também ENT_GP3, ENT_Rx_04 e [REQ 057] e [REQ058]; [REQxxx] é um modelo."
    )
    assert ingestion.extract_identifiers(text) == ["ENT01", "ENT_R3_05", "REQ057", "ENT_GP3", "ENT_Rx_04", "REQ058"]


def test_split_into_units_keeps_trailing_identifier_with_its_item():
    units = ingestion.split_into_units(CADERNO_LIKE_PAGE)
    assert units[0].startswith("Ponto 4")
    for n, unit in zip(range(41, 53), units[1:]):
        assert unit.startswith("• Requisito")
        assert unit.rstrip().endswith(f"[REQ{n:03d}]")


# --------------------------------------------------------------------------- #
# Chunk parameters                                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("size", "overlap"), [(100, 100), (100, 150), (0, 0), (100, -1)])
def test_validate_chunk_params_rejects_invalid(size, overlap):
    with pytest.raises(ValueError):
        ingestion.validate_chunk_params(size, overlap)


def test_validate_chunk_params_accepts_thesis_defaults():
    ingestion.validate_chunk_params(config.DEFAULT_CHUNK_SIZE, config.DEFAULT_CHUNK_OVERLAP)


# --------------------------------------------------------------------------- #
# RF-ING07 — identifier preservation                                          #
# --------------------------------------------------------------------------- #
def test_baseline_splitter_separates_identifiers_from_their_item():
    """Documents the problem RF-ING07 solves (the plain splitter cuts items)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=50, separators=config.CHUNK_SEPARATORS
    )
    chunks = splitter.split_text(CADERNO_LIKE_PAGE)
    broken = [item for item in ITEMS if not _chunks_containing_whole_item(chunks, item)]
    assert broken, "expected the baseline splitter to cut at least one requirement item"


def test_preserving_splitter_keeps_every_item_whole():
    chunks = ingestion.split_text_preserving_ids(CADERNO_LIKE_PAGE, chunk_size=400, chunk_overlap=50)
    for item in ITEMS:
        assert _chunks_containing_whole_item(chunks, item), item
    for chunk in chunks:
        assert len(chunk) <= 400
        assert chunk.count("[REQ") == len(re.findall(r"\[REQ\d{3}\]", chunk))


def test_identifier_with_space_is_never_split_even_in_oversized_units():
    long_line = ("palavra " * 30) + "[REQ 099] " + ("termo " * 30)
    chunks = ingestion.split_text_preserving_ids(long_line, chunk_size=120, chunk_overlap=20)
    assert any("[REQ099]" in c for c in chunks)
    for chunk in chunks:
        assert chunk.count("[REQ") == chunk.count("[REQ099]")


def test_build_chunks_metadata_and_identifiers():
    result = make_result(
        "Caderno de Encargos.pdf",
        [CADERNO_LIKE_PAGE, "Página sem identificadores."],
        chunk_size=300,
        chunk_overlap=50,
        doc_type="Caderno de Encargos",
        language="Português",
        version="R6",
    )
    assert result.strategy == "recursive+ids"
    assert result.source_file == "Caderno_de_Encargos_pdf"
    assert [c.metadata["chunk_index"] for c in result.chunks] == list(range(len(result.chunks)))
    for chunk in result.chunks:
        md = chunk.metadata
        assert REQUIRED_METADATA <= md.keys()
        assert (md["doc_type"], md["language"], md["version"]) == ("Caderno de Encargos", "Português", "R6")
        assert md["page"] in (1, 2)
        assert len(md["file_hash"]) == 64
        datetime.fromisoformat(md["indexed_at"])
        assert all(isinstance(v, (str, int, float, bool)) for v in md.values())
        found = {f"REQ{n}" for n in re.findall(r"\[REQ(\d{3})\]", chunk.page_content)}
        # req_ids lists only identifiers of the chunk's own units (never the overlap tail)
        assert {i for i in md["req_ids"].split(",") if i} <= found
    last = result.chunks[-1].metadata
    assert (last["page"], last["req_ids"]) == (2, "")
    assert {f"REQ{n:03d}" for n in range(41, 53)} <= set(result.identifiers)


def test_preserve_ids_off_uses_plain_recursive_strategy():
    result = make_result("doc.pdf", [CADERNO_LIKE_PAGE], chunk_size=300, chunk_overlap=50, preserve_ids=False)
    assert result.strategy == "recursive"


def test_prepared_documents_use_delimiter_strategy():
    result = make_result("RAG_requisitos.pdf", ["Bloco A [REQ 001] $ Bloco B $ $ Bloco C"])
    assert result.strategy == "delimiter"
    assert [c.page_content for c in result.chunks] == ["Bloco A [REQ001]", "Bloco B", "Bloco C"]
    assert result.chunks[0].metadata["req_ids"] == "REQ001"


# --------------------------------------------------------------------------- #
# PDF loading                                                                 #
# --------------------------------------------------------------------------- #
def _make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_process_pdf_and_temp_file_cleanup(monkeypatch):
    created: list[str] = []
    original = tempfile.mkstemp

    def tracking_mkstemp(*args, **kwargs):
        fd, path = original(*args, **kwargs)
        created.append(path)
        return fd, path

    monkeypatch.setattr(ingestion.tempfile, "mkstemp", tracking_mkstemp)
    data = _make_pdf(["Primeira pagina [REQ 010] texto.", "Segunda pagina ENT01."])
    result = ingestion.process_pdf(data, "teste.pdf")
    assert result.n_pages == 2
    assert [c.metadata["page"] for c in result.chunks] == [1, 2]
    assert result.chunks[0].metadata["req_ids"] == "REQ010"
    assert result.chunks[1].metadata["req_ids"] == "ENT01"
    assert result.file_hash == ingestion.compute_file_hash(data)
    assert created and not any(Path(p).exists() for p in created)


def test_temp_file_removed_when_parsing_fails(monkeypatch):
    created: list[str] = []
    original = tempfile.mkstemp

    def tracking_mkstemp(*args, **kwargs):
        fd, path = original(*args, **kwargs)
        created.append(path)
        return fd, path

    monkeypatch.setattr(ingestion.tempfile, "mkstemp", tracking_mkstemp)
    with pytest.raises(Exception):
        ingestion.process_pdf(b"this is not a pdf", "broken.pdf")
    assert created and not any(Path(p).exists() for p in created)


def test_process_pdf_rejects_invalid_chunk_params_before_parsing():
    with pytest.raises(ValueError):
        ingestion.process_pdf(b"irrelevant", "x.pdf", chunk_size=100, chunk_overlap=100)
