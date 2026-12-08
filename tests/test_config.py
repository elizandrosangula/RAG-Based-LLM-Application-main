import pytest

from src import config


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("14.2-TecnologiasReferenciaJustica_v2.pdf", "14_2_TecnologiasReferenciaJustica_v2_pdf"),
        ("14_2 TecnologiasReferenciaJustica v2.pdf", "14_2_TecnologiasReferenciaJustica_v2_pdf"),
        ("Especificação Técnica (v2).PDF", "Especificacao_Tecnica_v2_PDF"),
        ("C:\\docs\\Caderno de Encargos.pdf", "Caderno_de_Encargos_pdf"),
        ("folder/sub/input.pdf", "input_pdf"),
        ("RAG_prepared;doc:1.pdf", "RAG_prepared_doc_1_pdf"),
        ("???.pdf", "pdf"),
        ("", "document"),
    ],
)
def test_normalize_filename(raw, expected):
    assert config.normalize_filename(raw) == expected


def test_normalize_filename_is_idempotent():
    name = config.normalize_filename("Manual do Utilizador - R6 (final).pdf")
    assert config.normalize_filename(name) == name


def test_normalize_filename_matches_legacy_ids_without_accents():
    # The previous app used str.translate on " .-,;:" -> "_"; IDs already in the
    # vector store must keep mapping to the same document.
    legacy = "Cadernos de Encargos-Back.Office.pdf".translate(
        str.maketrans({" ": "_", ".": "_", "-": "_", ",": "_", ";": "_", ":": "_"})
    )
    assert config.normalize_filename("Cadernos de Encargos-Back.Office.pdf") == legacy


def test_thesis_defaults():
    assert config.LLM_MODEL == "llama3.2:3b"
    assert config.EMBEDDING_MODEL == "nomic-embed-text:latest"
    assert config.LLM_TEMPERATURE == 0.1
    assert (config.DEFAULT_CHUNK_SIZE, config.DEFAULT_CHUNK_OVERLAP) == (1500, 100)
    assert (config.EMBEDDING_TOP_K, config.RERANK_TOP_K) == (10, 3)
    assert config.HNSW_SPACE == "cosine"


def test_app_defaults_after_final_v1():
    assert config.USE_TASK_PREFIXES is True
    assert config.DEFAULT_CROSS_LINGUAL_MODE == "cosine_fallback"
    assert config.DEFAULT_ABSTAIN_BELOW_THRESHOLD is False
    assert (config.SIMILARITY_THRESHOLD, config.CROSS_LINGUAL_COSINE_THRESHOLD) == (0.35, 0.55)
    assert (config.HNSW_SEARCH_EF, config.HNSW_CONSTRUCTION_EF) == (100, 200)
