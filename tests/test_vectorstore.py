from src import config, vectorstore
from tests.conftest import FakeEmbeddingFunction, make_result

PAGES_A = [
    "• O BackOffice usa a base de dados Oracle Enterprise Edition. [REQ072]",
    "• O motor de pesquisa de conteúdos é o ElasticSearch. [REQ073]",
]
PAGES_B = ["• Manual: o utilizador autentica-se com LDAP no portal. [REQ090]"]


def ids_of(collection) -> set[str]:
    return set(collection.get(include=[])["ids"])


# --------------------------------------------------------------------------- #
# where filters (RF-RET03)                                                    #
# --------------------------------------------------------------------------- #
def test_build_where_filter():
    assert vectorstore.build_where_filter() is None
    assert vectorstore.build_where_filter("All", "All", "All") is None
    assert vectorstore.build_where_filter("Caderno de Encargos") == {"doc_type": "Caderno de Encargos"}
    assert vectorstore.build_where_filter(None, "English", "R6") == {
        "$and": [{"language": "English"}, {"version": "R6"}]
    }
    assert vectorstore.build_where_filter("Outro", "Português", "R1") == {
        "$and": [{"doc_type": "Outro"}, {"language": "Português"}, {"version": "R1"}]
    }


def test_query_respects_metadata_filters(collection):
    vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A, doc_type="Caderno de Encargos", version="R6"))
    vectorstore.upsert_document(collection, make_result("manual.pdf", PAGES_B, doc_type="Manual do Utilizador", language="English"))

    everything = vectorstore.query(collection, "base de dados Oracle", top_k=10)
    assert {c.source_file for c in everything} == {"caderno_pdf", "manual_pdf"}

    only_manual = vectorstore.query(
        collection, "base de dados Oracle", top_k=10,
        where=vectorstore.build_where_filter("Manual do Utilizador"),
    )
    assert only_manual and {c.metadata["doc_type"] for c in only_manual} == {"Manual do Utilizador"}

    combined = vectorstore.query(
        collection, "pesquisa", top_k=10, where=vectorstore.build_where_filter("Caderno de Encargos", None, "R6")
    )
    assert combined and all(c.metadata["version"] == "R6" for c in combined)

    assert vectorstore.query(collection, "Oracle", where=vectorstore.build_where_filter(version="R1")) == []


def test_query_top_k_larger_than_collection_and_distances(collection):
    vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A))
    results = vectorstore.query(collection, "Oracle Enterprise", top_k=50)
    assert len(results) == 2
    assert results[0].distance <= results[1].distance
    assert results[0].similarity == 1 - results[0].distance
    assert results[0].clean_text.startswith("•")
    assert results[0].text.startswith("Document: caderno_pdf Page: ")


def test_query_on_empty_collection(collection):
    assert vectorstore.query(collection, "anything") == []
    assert vectorstore.query(collection, "   ") == []


# --------------------------------------------------------------------------- #
# RF-ING05 — idempotent ingestion and de-duplication                          #
# --------------------------------------------------------------------------- #
def test_reprocessing_same_document_is_unchanged(collection):
    first = vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A))
    assert first.status == "added" and first.chunks_added == 2
    again = vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A))
    assert again.status == "unchanged"
    assert collection.count() == 2


def test_reindex_with_new_parameters_replaces_without_stale_chunks(collection):
    long_pages = [("• Item longo sobre requisitos técnicos do sistema. [REQ0%02d]\n" % n) * 1 for n in range(10, 40)]
    page = "\n".join(long_pages)
    vectorstore.upsert_document(collection, make_result("spec.pdf", [page], chunk_size=200, chunk_overlap=20))
    small_ids = ids_of(collection)
    report = vectorstore.upsert_document(collection, make_result("spec.pdf", [page], chunk_size=1500, chunk_overlap=100))
    assert report.status == "replaced"
    assert report.chunks_removed == len(small_ids) - report.chunks_added
    metas = collection.get(include=["metadatas"])["metadatas"]
    assert {m["chunk_size"] for m in metas} == {1500}
    assert collection.count() == report.chunks_added


def test_same_content_under_another_name_is_deduplicated_by_hash(collection):
    vectorstore.upsert_document(collection, make_result("14.2-Tecnologias.pdf", PAGES_A, content_key="same-bytes"))
    report = vectorstore.upsert_document(collection, make_result("14_2 Tecnologias (copy).pdf", PAGES_A, content_key="same-bytes"))
    assert report.status == "replaced"
    docs = vectorstore.list_documents(collection)
    assert [d.source_file for d in docs] == ["14_2_Tecnologias_copy_pdf"]
    assert collection.count() == 2


def test_metadata_change_triggers_reindex(collection):
    vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A, version="R5"))
    report = vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A, version="R6"))
    assert report.status == "replaced"
    assert {m["version"] for m in collection.get(include=["metadatas"])["metadatas"]} == {"R6"}


def test_chunk_ids_follow_thesis_format(collection):
    vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A))
    assert ids_of(collection) == {"caderno_pdf_page_1_0", "caderno_pdf_page_2_1"}


# --------------------------------------------------------------------------- #
# Knowledge-base management                                                   #
# --------------------------------------------------------------------------- #
def test_list_delete_stats_and_clear(chroma_client, collection):
    vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A, doc_type="Caderno de Encargos"))
    vectorstore.upsert_document(collection, make_result("manual.pdf", PAGES_B))

    docs = {d.source_file: d for d in vectorstore.list_documents(collection)}
    assert docs["caderno_pdf"].n_chunks == 2 and docs["caderno_pdf"].doc_type == "Caderno de Encargos"
    assert docs["caderno_pdf"].file_name == "caderno.pdf" and docs["caderno_pdf"].indexed_at

    stats = vectorstore.get_stats(collection)
    assert (stats["n_documents"], stats["n_chunks"]) == (2, 3)
    assert stats["last_indexed_at"] == max(d.indexed_at for d in docs.values())

    assert vectorstore.delete_document(collection, "manual_pdf") == 1
    assert [d.source_file for d in vectorstore.list_documents(collection)] == ["caderno_pdf"]

    fresh = vectorstore.clear_collection(chroma_client, "test", FakeEmbeddingFunction())
    assert fresh.count() == 0


def test_legacy_chunks_without_new_metadata_are_listed(collection):
    collection.upsert(ids=["old_doc_pdf_page_1_0"], documents=["Document: old_doc_pdf Page: 1 texto"], metadatas=[{"page": 1}])
    docs = vectorstore.list_documents(collection)
    assert docs[0].source_file == "old_doc_pdf" and docs[0].indexed_at is None
    assert vectorstore.delete_document(collection, "old_doc_pdf") == 1


def test_strip_source_prefix():
    assert vectorstore.strip_source_prefix("Document: a_pdf Page: 12 Texto aqui") == "Texto aqui"
    assert vectorstore.strip_source_prefix("Texto sem prefixo") == "Texto sem prefixo"


def test_client_disables_telemetry(chroma_client):
    assert chroma_client.get_settings().anonymized_telemetry is False
    assert config.COLLECTION_NAME == "rag-app"


# --------------------------------------------------------------------------- #
# HNSW search breadth and index health                                        #
# --------------------------------------------------------------------------- #
def test_new_collection_returns_the_exact_cosine_top_k(chroma_client):
    """With search_ef = 100 the HNSW top-10 equals brute-force cosine; ChromaDB's default
    (search_ef = 10) misses true neighbours for most of these queries (recall ≈ 0.91)."""
    import numpy as np

    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(1000, 16))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    queries = rng.normal(size=(30, 16))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    collection = vectorstore.get_collection(chroma_client, "hnsw", FakeEmbeddingFunction())
    assert collection.metadata["hnsw:search_ef"] == config.HNSW_SEARCH_EF == 100
    assert collection.metadata["hnsw:construction_ef"] == config.HNSW_CONSTRUCTION_EF == 200
    collection.add(ids=[str(i) for i in range(len(vectors))], embeddings=vectors.tolist())
    found = collection.query(query_embeddings=queries.tolist(), n_results=10, include=[])["ids"]
    exact = [{str(i) for i in np.argsort(-(vectors @ q))[:10]} for q in queries]
    assert [set(ids) for ids in found] == exact


class PrefixedEmbedder(FakeEmbeddingFunction):
    use_task_prefixes = True

    def embed_documents(self, texts):
        return self(texts)


def test_index_problems_flags_old_hnsw_settings_and_prefix_mismatch(chroma_client, collection):
    assert vectorstore.index_problems(collection, use_task_prefixes=True) == []  # empty: nothing to warn about

    vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES_A))  # embedded without prefixes
    assert vectorstore.index_problems(collection, use_task_prefixes=False) == []
    [problem] = vectorstore.index_problems(collection, use_task_prefixes=True)
    assert "without nomic task prefixes" in problem

    legacy = chroma_client.create_collection(  # created by the earlier version: ChromaDB's default search_ef
        "legacy", embedding_function=FakeEmbeddingFunction(), metadata={"hnsw:space": "cosine"}
    )
    vectorstore.upsert_document(legacy, make_result("caderno.pdf", PAGES_A), embedder=PrefixedEmbedder())
    [problem] = vectorstore.index_problems(legacy, use_task_prefixes=True)
    assert "search_ef = ChromaDB's default (10)" in problem
    assert len(vectorstore.index_problems(legacy, use_task_prefixes=False)) == 2

    rebuilt = vectorstore.clear_collection(chroma_client, "legacy", FakeEmbeddingFunction())
    vectorstore.upsert_document(rebuilt, make_result("caderno.pdf", PAGES_A), embedder=PrefixedEmbedder())
    assert vectorstore.index_problems(rebuilt, use_task_prefixes=True) == []
