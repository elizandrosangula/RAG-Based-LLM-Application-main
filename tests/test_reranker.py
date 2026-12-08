import math

import pytest

from src import config, reranker
from src.vectorstore import RetrievedChunk


def chunk(cid: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(id=cid, text=text, metadata={"source_file": "doc_pdf", "page": 1}, distance=0.4)


def test_sigmoid_values_and_stability():
    assert reranker.sigmoid(0) == 0.5
    assert reranker.sigmoid(2) == pytest.approx(1 / (1 + math.exp(-2)))
    assert reranker.sigmoid(-2) == pytest.approx(1 - reranker.sigmoid(2))
    assert reranker.sigmoid(1000) == 1.0
    assert reranker.sigmoid(-1000) == 0.0  # no OverflowError


@pytest.mark.parametrize(
    ("score", "threshold", "expected"),
    [
        (0.90, None, "High"),
        (0.75, None, "High"),
        (0.7499, None, "Medium"),
        (0.45, None, "Medium"),
        (0.4499, None, "Low"),
        (0.10, None, "Low"),
        (None, None, "N/A"),
        (0.50, 0.60, "Low"),  # below the relevance threshold is never Medium/High
        (0.80, 0.35, "High"),
    ],
)
def test_confidence_label(score, threshold, expected):
    assert reranker.confidence_label(score, threshold) == expected


def test_thesis_thresholds():
    assert (config.CONFIDENCE_HIGH, config.CONFIDENCE_MEDIUM) == (0.75, 0.45)
    # app relevance threshold = the calibrated one for the app's embedding setting (task prefixes on)
    assert config.USE_TASK_PREFIXES and config.SIMILARITY_THRESHOLD == config.CALIBRATED_CE_THRESHOLD == 0.35
    assert config.CALIBRATED_CE_THRESHOLD_NO_PREFIXES == 0.30


class LogitModel:
    def __init__(self, logits):
        self.logits = logits
        self.kwargs = None

    def predict(self, pairs, **kwargs):
        self.kwargs = kwargs
        return self.logits[: len(pairs)]


def test_rerank_orders_by_sigmoid_and_selects_top_k():
    chunks = [chunk(f"c{i}", f"text {i}") for i in range(5)]
    model = LogitModel([-2.0, 3.0, 0.5, -6.0, 1.5])
    result = reranker.rerank(model, "q", chunks, top_k=3, threshold=0.35)
    assert [s.chunk.id for s in result.scored] == ["c1", "c4", "c2", "c0", "c3"]
    assert [s.rank for s in result.scored] == [1, 2, 3, 4, 5]
    assert [s.chunk.id for s in result.selected] == ["c1", "c4", "c2"]
    assert result.best_score == pytest.approx(reranker.sigmoid(3.0))
    assert all(0.0 <= s.score <= 1.0 for s in result.scored)
    assert result.confidence == "High"
    assert not result.below_threshold
    # raw logits are requested explicitly (no activation applied by the library)
    assert "activation_fct" in model.kwargs


def test_irrelevant_context_is_low_confidence_and_below_threshold():
    """Regression: the logits observed in the failed Q03 run (-3.594, -3.624, -3.624)
    were displayed as 0.95/0.60/0.60 by the old min-max scaling. They must be Low."""
    chunks = [chunk(f"c{i}", "x") for i in range(3)]
    result = reranker.rerank(LogitModel([-3.594, -3.624, -3.624]), "q", chunks, top_k=3, threshold=0.35)
    assert result.best_score == pytest.approx(0.0268, abs=1e-3)
    assert result.below_threshold
    assert result.confidence == "Low"


def test_empty_candidates():
    result = reranker.rerank(LogitModel([]), "q", [], top_k=3)
    assert result.scored == [] and result.best_score is None
    assert result.below_threshold and result.confidence == "N/A"


def test_predict_logits_supports_new_sentence_transformers_api():
    class NewApiModel:  # signature of sentence-transformers >= 4 (no **kwargs)
        def predict(self, pairs, activation_fn=None, convert_to_numpy=True, show_progress_bar=None):
            assert activation_fn is not None
            return [1.0 for _ in pairs]

    assert reranker.predict_logits(NewApiModel(), "q", ["a", "b"]) == [1.0, 1.0]


def test_local_model_detection(tmp_path):
    assert not reranker.local_model_available(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    assert not reranker.local_model_available(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"0")
    assert reranker.local_model_available(tmp_path)
