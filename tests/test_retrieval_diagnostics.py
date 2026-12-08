"""Vector-search diagnostic: exact top-k, recall@k and the reranked-context check."""

import math

import numpy as np

from tests.conftest import FakeCrossEncoder
from tests.test_review_fixes import load_script

diag = load_script("retrieval_diagnostics")


def make_index():
    # four 2-D chunks at increasing angles from the x axis
    angles = [0.0, 0.2, 0.4, 1.4]
    ids = ["c0", "c1", "c2", "c3"]
    vectors = [[math.cos(a), math.sin(a)] for a in angles]
    docs = ["alpha beta", "alpha", "gamma", "delta"]
    return {"ids": ids, "unit": diag.unit_rows(vectors), "docs": docs, "metas": [{}] * 4, "search_ef": 10}


def test_collection_name_follows_the_evaluation_naming():
    variant = {"chunk_size": 1500, "chunk_overlap": 100, "use_task_prefixes": False}
    assert diag.collection_name(variant) == "eval_cs1500_ov100_ids"
    assert diag.collection_name({**variant, "use_task_prefixes": True}) == "eval_cs1500_ov100_ids_tp"
    assert diag.collection_name({**variant, "chunk_size": 500}, preserve_ids=False) == "eval_cs500_ov100"


def test_exact_top_k_returns_closest_chunks_with_cosine_distances():
    index = make_index()
    ids, dist = diag.exact_top_k(index["unit"], index["ids"], [1.0, 0.0], 2)
    assert ids == ["c0", "c1"]
    assert np.allclose(dist, [0.0, 1 - math.cos(0.2)])
    assert diag.recall_at_k(["c0", "c3"], ["c0", "c1"]) == 0.5


def test_diagnose_variant_flags_neighbours_missed_by_the_approximate_search():
    index = make_index()
    variant = {"top_k": 3, "rerank_top_k": 1, "use_reranker": True, "cross_lingual_mode": "off"}
    records = [
        # the stored search returned c3 instead of the true 2nd neighbour c1
        {"id": "Q1", "question": "alpha", "retrieved_ids": ["c0", "c2", "c3"],
         "retrieved_distances": [0.0, 1 - math.cos(0.4), 1 - math.cos(1.4)], "context_ids": ["c0"]},
        {"id": "Q2", "question": "alpha", "retrieved_ids": ["c0", "c1", "c2"],
         "retrieved_distances": [0.0, 1 - math.cos(0.2), 1 - math.cos(0.4)], "context_ids": ["c0"]},
        {"id": "Q3", "question": "alpha", "retrieved_ids": [], "error": "LLM failed"},  # skipped
    ]
    result = diag.diagnose_variant(records, variant, index, lambda text: [1.0, 0.0], FakeCrossEncoder())
    s = result["summary"]
    assert (s["n"], s["exact_sets"], s["exact_top3_missed"]) == (2, 1, 1)
    assert s["recall_mean"] == round((2 / 3 + 1) / 2, 3)
    assert s["max_distance_gap"] < 1e-12  # query embedding reproduced
    assert (s["context_reproduced"], s["context_changed"]) == (2, 0)
    assert s["effective_ef"] == 10


def test_rerank_check_is_skipped_for_cross_lingual_or_unreranked_variants():
    index = make_index()
    record = {"id": "Q1", "question": "alpha", "retrieved_ids": ["c0"], "retrieved_distances": [0.0]}
    for variant in (
        {"top_k": 1, "rerank_top_k": 1, "use_reranker": False, "cross_lingual_mode": "off"},
        {"top_k": 1, "rerank_top_k": 1, "use_reranker": True, "cross_lingual_mode": "translate"},
    ):
        result = diag.diagnose_variant([record], variant, index, lambda text: [1.0, 0.0], FakeCrossEncoder())
        assert "context_changed" not in result["summary"]
