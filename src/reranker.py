"""Cross-encoder reranking (dissertation Sections 2.3.3, 4.5 stage 3 and 5.3.2).

``ms-marco-MiniLM-L-6-v2`` jointly scores each (question, chunk) pair. Its raw
output is an unbounded logit; it is converted to a calibrated relevance score
in [0, 1] with the logistic sigmoid ``1 / (1 + exp(-logit))``. That score
drives the relevance threshold (abstention) and the confidence indicator
(RNF-06), replacing the previous min-max rescaling, which always produced
"High"/"Medium" even for irrelevant context.
"""

from __future__ import annotations

import os

# transformers would otherwise import TensorFlow when it is installed, which
# slows start-up considerably and is not needed (the reranker runs on PyTorch).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import inspect  # noqa: E402
import math  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Sequence  # noqa: E402

from src import config  # noqa: E402
from src.vectorstore import RetrievedChunk  # noqa: E402

_MODEL_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


# --------------------------------------------------------------------------- #
# Model loading                                                               #
# --------------------------------------------------------------------------- #
def local_model_available(path: str | Path = config.RERANK_MODEL_LOCAL_DIR) -> bool:
    folder = Path(path)
    return (
        folder.is_dir()
        and (folder / "config.json").is_file()
        and any((folder / name).is_file() for name in _MODEL_WEIGHT_FILES)
    )


def hf_cache_available(model_id: str = config.RERANK_MODEL_HF_ID) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_id, "config.json")
        return isinstance(cached, str)
    except Exception:  # noqa: BLE001
        return False


def model_origin() -> str:
    """Where the reranker will be loaded from (for the System Status panel)."""
    if local_model_available():
        return "local folder"
    if hf_cache_available():
        return "Hugging Face cache"
    return "not downloaded"


def load_cross_encoder() -> Any:
    """Load the cross-encoder, preferring the local folder (fully offline).

    Order: ``./ms-marco-MiniLM-L-6-v2`` -> Hugging Face cache (no network) ->
    one-time download from the Hugging Face hub (only model weights are
    downloaded; no user data is ever sent).
    """
    from sentence_transformers import CrossEncoder

    if local_model_available():
        return CrossEncoder(str(config.RERANK_MODEL_LOCAL_DIR), local_files_only=True)
    try:
        return CrossEncoder(config.RERANK_MODEL_HF_ID, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet
        return CrossEncoder(config.RERANK_MODEL_HF_ID)


@lru_cache(maxsize=1)
def get_cross_encoder() -> Any:
    """Process-wide cached model for CLI / evaluation use (the UI uses st.cache_resource)."""
    return load_cross_encoder()


# --------------------------------------------------------------------------- #
# Scoring                                                                     #
# --------------------------------------------------------------------------- #
def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def confidence_label(score: float | None, threshold: float | None = None) -> str:
    """High >= 0.75, Medium >= 0.45, Low otherwise (or below the relevance threshold)."""
    if score is None:
        return "N/A"
    if threshold is not None and score < threshold:
        return "Low"
    if score >= config.CONFIDENCE_HIGH:
        return "High"
    if score >= config.CONFIDENCE_MEDIUM:
        return "Medium"
    return "Low"


def predict_logits(model: Any, question: str, texts: Sequence[str]) -> list[float]:
    """Raw cross-encoder logits for each (question, text) pair."""
    if not texts:
        return []
    import torch

    pairs = [(question, text) for text in texts]
    # sentence-transformers <= 3 calls it ``activation_fct``; >= 4 renamed it ``activation_fn``.
    try:
        params = inspect.signature(model.predict).parameters
    except (TypeError, ValueError):
        params = {}
    activation_kw = "activation_fn" if "activation_fn" in params else "activation_fct"
    raw = model.predict(
        pairs,
        **{activation_kw: torch.nn.Identity()},
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [float(x) for x in raw]


@dataclass
class ScoredChunk:
    chunk: RetrievedChunk
    logit: float
    score: float
    rank: int = 0
    selected: bool = False


@dataclass
class RerankResult:
    scored: list[ScoredChunk] = field(default_factory=list)  # all candidates, best first
    top_k: int = config.RERANK_TOP_K
    threshold: float = config.SIMILARITY_THRESHOLD

    @property
    def selected(self) -> list[ScoredChunk]:
        return [s for s in self.scored if s.selected]

    @property
    def best_score(self) -> float | None:
        return self.scored[0].score if self.scored else None

    @property
    def below_threshold(self) -> bool:
        """True when even the best chunk is not relevant enough (honest abstention)."""
        return self.best_score is None or self.best_score < self.threshold

    @property
    def confidence(self) -> str:
        """Confidence reflects the strength of the best supporting evidence."""
        return confidence_label(self.best_score, self.threshold)


def rerank(
    model: Any,
    question: str,
    chunks: Sequence[RetrievedChunk],
    top_k: int = config.RERANK_TOP_K,
    threshold: float = config.SIMILARITY_THRESHOLD,
) -> RerankResult:
    """Score every candidate, sort by calibrated relevance and select the ``top_k`` best.

    The cross-encoder receives the chunk text *without* the ``Document: ... Page: ...``
    prefix: the prefix carries no relevance signal and would consume part of the
    512-token window of MiniLM, truncating the end of long chunks (where
    identifiers such as [REQ057] usually appear). Source prepending is kept in
    the stored/embedded text, as in the dissertation.
    """
    logits = predict_logits(model, question, [c.clean_text for c in chunks])
    scored = [ScoredChunk(chunk=c, logit=lg, score=sigmoid(lg)) for c, lg in zip(chunks, logits)]
    scored.sort(key=lambda s: s.score, reverse=True)
    for rank, item in enumerate(scored, start=1):
        item.rank = rank
        item.selected = rank <= top_k
    return RerankResult(scored=scored, top_k=top_k, threshold=threshold)
