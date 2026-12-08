"""RAG pipeline orchestrator (C4 L3 "RAG Pipeline Orchestrator", Section 4.5).

    embed query -> retrieve (top-k cosine) -> rerank (cross-encoder, top-k')
    -> relevance threshold -> prompt -> generate (streaming)

Each stage is timed (``retrieval_ms``, ``translation_ms``, ``rerank_ms``,
``generation_ms``, ``first_token_ms``, ``total_s``) for the UI metadata card and
for the latency analysis of the evaluation (Section 6.2.6).

Cross-lingual handling (see ``config.CROSS_LINGUAL_MODES``): the cross-encoder
is English-only, so when the question and the retrieved documents are in
different languages the pipeline can fall back to cosine similarity or
translate the query locally before reranking.

The pipeline receives its collaborators (collection, embedder, cross-encoder,
chat function) as arguments, so they can be replaced independently (RNF-08) and
faked in tests.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from src import config, llm, reranker, vectorstore
from src.reranker import RerankResult
from src.vectorstore import RetrievedChunk


@dataclass
class RetrievalSettings:
    top_k: int = config.EMBEDDING_TOP_K
    rerank_top_k: int = config.RERANK_TOP_K
    similarity_threshold: float = config.SIMILARITY_THRESHOLD
    use_reranker: bool = True
    abstain_below_threshold: bool = True
    where: dict | None = None
    cross_lingual_mode: str = config.DEFAULT_CROSS_LINGUAL_MODE
    cross_lingual_cosine_threshold: float = config.CROSS_LINGUAL_COSINE_THRESHOLD

    def __post_init__(self) -> None:
        if self.top_k < 1 or self.rerank_top_k < 1:
            raise ValueError("top_k and rerank_top_k must be >= 1.")
        if self.cross_lingual_mode not in config.CROSS_LINGUAL_MODES:
            raise ValueError(f"cross_lingual_mode must be one of {config.CROSS_LINGUAL_MODES}.")
        self.rerank_top_k = min(self.rerank_top_k, self.top_k)

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "rerank_top_k": self.rerank_top_k,
            "similarity_threshold": self.similarity_threshold,
            "use_reranker": self.use_reranker,
            "abstain_below_threshold": self.abstain_below_threshold,
            "where": self.where,
            "cross_lingual_mode": self.cross_lingual_mode,
            "cross_lingual_cosine_threshold": self.cross_lingual_cosine_threshold,
        }


@dataclass
class Timings:
    retrieval_ms: float = 0.0
    translation_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    first_token_ms: float | None = None
    total_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "retrieval_ms": round(self.retrieval_ms, 1),
            "translation_ms": round(self.translation_ms, 1),
            "rerank_ms": round(self.rerank_ms, 1),
            "generation_ms": round(self.generation_ms, 1),
            "first_token_ms": None if self.first_token_ms is None else round(self.first_token_ms, 1),
            "total_s": round(self.total_s, 3),
        }


@dataclass
class PreparedQuery:
    question: str
    settings: RetrievalSettings
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    rerank: RerankResult | None = None
    context_chunks: list[RetrievedChunk] = field(default_factory=list)
    context_text: str = ""
    abstained: bool = False
    abstention_message: str | None = None
    timings: Timings = field(default_factory=Timings)
    started_at: float = 0.0
    mode: str = "rag"  # "rag" | "standalone"
    query_language: str | None = None
    docs_language: str | None = None
    cross_lingual: bool = False
    cross_lingual_strategy: str | None = None  # "cosine_fallback" | "translate"
    translated_query: str | None = None
    cross_lingual_note: str | None = None
    llm_usage: dict[str, Any] = field(default_factory=dict)

    @property
    def uses_cosine_scores(self) -> bool:
        return self.cross_lingual_strategy == "cosine_fallback" or (self.rerank is None and bool(self.retrieved))

    @property
    def best_score(self) -> float | None:
        """Best calibrated cross-encoder score (None when the cross-encoder is not used for gating)."""
        if self.rerank is None or self.cross_lingual_strategy == "cosine_fallback":
            return None
        return self.rerank.best_score

    @property
    def best_cosine(self) -> float | None:
        return self.retrieved[0].similarity if self.retrieved else None

    @property
    def confidence(self) -> str:
        if self.mode == "standalone":
            return "N/A"
        if not self.retrieved:
            return "Low"
        if self.cross_lingual_strategy == "cosine_fallback":
            return "Low" if self.abstained else "N/A"
        return self.rerank.confidence if self.rerank else "N/A"


@dataclass
class PipelineResult:
    prepared: PreparedQuery
    answer: str

    def to_record(self) -> dict[str, Any]:
        """Serializable record used by the evaluation scripts."""
        p = self.prepared
        scores = {s.chunk.id: s for s in p.rerank.scored} if p.rerank else {}
        return {
            "question": p.question,
            "mode": p.mode,
            "answer": self.answer,
            "abstained": p.abstained,
            "confidence": p.confidence,
            "best_score": p.best_score,
            "best_cosine": p.best_cosine,
            "query_language": p.query_language,
            "docs_language": p.docs_language,
            "cross_lingual": p.cross_lingual,
            "cross_lingual_strategy": p.cross_lingual_strategy,
            "translated_query": p.translated_query,
            "llm_usage": p.llm_usage,
            "contexts": [c.clean_text for c in p.context_chunks],
            "context_ids": [c.id for c in p.context_chunks],
            "context_sources": [{"source_file": c.source_file, "page": c.page} for c in p.context_chunks],
            "context_scores": [scores[c.id].score if c.id in scores else None for c in p.context_chunks],
            "retrieved_ids": [c.id for c in p.retrieved],
            "retrieved_distances": [c.distance for c in p.retrieved],
            "settings": p.settings.to_dict(),
            "timings": p.timings.to_dict(),
        }


# --------------------------------------------------------------------------- #
# Language detection (heuristic, PT vs EN)                                    #
# --------------------------------------------------------------------------- #
_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
_ACCENTED = re.compile(r"[ãõçáéíóúâêôà]", re.IGNORECASE)
# Function words that exist in only one of the two languages. Ambiguous words
# ("a", "as", "do", "no", "o", "e") and "de" — frequent inside Portuguese
# proper names used in English questions ("caderno de encargos") — are excluded.
_PT_WORDS = frozenset(
    "que da das dos em na nas nos um uma uns umas qual quais como onde quando porque porquê quem quanto "
    "quantos quanta quantas não são está estão existe existem deve devem tem têm usa usam utiliza pelo pela "
    "pelos pelas sobre para com ao aos à às é ou se mais também foi ser seu sua seus suas este esta estes "
    "estas isso isto pode podem requisito requisitos documento documentos sistema entre sem até".split()
)
_EN_WORDS = frozenset(
    "what which how does did the is are was were where when why who whom of and to in with from for on by "
    "this that these those it its be been can could should must specify specifies use uses used there any "
    "all about between into than then they their have has".split()
)


def language_scores(text: str) -> tuple[int, int]:
    """(Portuguese markers, English markers) found in ``text``."""
    pt = en = 0
    for word in _WORD.findall(text):
        lower = word.lower()
        if lower in _PT_WORDS or _ACCENTED.search(lower):
            pt += 1
        elif lower in _EN_WORDS:
            en += 1
    return pt, en


def detect_language(text: str) -> str:
    """"pt" or "en" by counting language-exclusive markers (ties -> "en")."""
    pt, en = language_scores(text)
    return "pt" if pt > en else "en"


def looks_portuguese(text: str) -> bool:
    return detect_language(text) == "pt"


def majority_language(chunks: list[RetrievedChunk], sample: int = 5) -> str | None:
    votes = Counter(detect_language(c.clean_text) for c in chunks[:sample] if c.clean_text.strip())
    return votes.most_common(1)[0][0] if votes else None


# --------------------------------------------------------------------------- #
# Abstention messages (short, no internal numbers: those are in the metadata) #
# --------------------------------------------------------------------------- #
def abstention_message(question: str) -> str:
    if looks_portuguese(question):
        return "Os documentos fornecidos não contêm informação suficientemente relevante para responder a esta pergunta."
    return "The provided documents do not contain sufficiently relevant information to answer this question."


def no_documents_message(question: str, filtered: bool) -> str:
    if looks_portuguese(question):
        return (
            "Não há documentos indexados que correspondam aos filtros selecionados."
            if filtered
            else "A base de conhecimento está vazia. Carregue e processe documentos na barra lateral."
        )
    return (
        "No indexed documents match the selected filters."
        if filtered
        else "The knowledge base is empty. Upload and process documents in the sidebar."
    )


# --------------------------------------------------------------------------- #
# Orchestrator                                                                #
# --------------------------------------------------------------------------- #
def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class RAGPipeline:
    def __init__(
        self,
        collection: Any,
        reranker_model: Any | None = None,
        llm_model: str = config.LLM_MODEL,
        temperature: float = config.LLM_TEMPERATURE,
        chat_fn: Callable[..., Any] | None = None,
        embedder: Any | None = None,
        num_ctx: int = config.LLM_NUM_CTX,
        num_predict: int | None = config.LLM_NUM_PREDICT,
    ) -> None:
        self.collection = collection
        self.reranker_model = reranker_model
        self.llm_model = llm_model
        self.temperature = temperature
        self.chat_fn = chat_fn
        self.embedder = embedder
        self.num_ctx = num_ctx
        self.num_predict = num_predict  # answer token cap (None = no cap)

    def _retrieve(self, prepared: PreparedQuery, text: str) -> list[RetrievedChunk]:
        t0 = time.perf_counter()
        chunks = vectorstore.query(
            self.collection, text, prepared.settings.top_k, prepared.settings.where, embedder=self.embedder
        )
        prepared.timings.retrieval_ms += _ms_since(t0)
        return chunks

    def _rerank(self, prepared: PreparedQuery, text: str) -> RerankResult:
        t0 = time.perf_counter()
        result = reranker.rerank(
            self.reranker_model,
            text,
            prepared.retrieved,
            top_k=prepared.settings.rerank_top_k,
            threshold=prepared.settings.similarity_threshold,
        )
        prepared.timings.rerank_ms += _ms_since(t0)
        return result

    # -- stages ------------------------------------------------------------ #
    def prepare(self, question: str, settings: RetrievalSettings | None = None) -> PreparedQuery:
        """Retrieve and rerank; decide whether the system must abstain."""
        settings = settings or RetrievalSettings()
        prepared = PreparedQuery(question=question, settings=settings, started_at=time.perf_counter())
        prepared.retrieved = self._retrieve(prepared, question)

        if not prepared.retrieved:
            prepared.abstained = True
            prepared.abstention_message = no_documents_message(question, filtered=settings.where is not None)
            return prepared

        if not settings.use_reranker:
            # Experiment E4 "without reranking": the top-k chunks go straight to the LLM.
            prepared.context_chunks = list(prepared.retrieved)
            prepared.context_text = llm.format_context(prepared.context_chunks)
            return prepared
        if self.reranker_model is None:
            raise ValueError("use_reranker=True requires a cross-encoder model.")

        prepared.query_language = detect_language(question)
        prepared.docs_language = majority_language(prepared.retrieved)
        mismatch = prepared.docs_language is not None and prepared.query_language != prepared.docs_language
        strategy = settings.cross_lingual_mode if mismatch else "off"

        rerank_text = question
        if strategy == "translate":
            t0 = time.perf_counter()
            try:
                translated = llm.translate_query(
                    question, prepared.docs_language, self.llm_model, self.chat_fn, self.num_ctx
                )
            except llm.LLMError as exc:
                translated = ""
                prepared.cross_lingual_note = f"translation failed ({exc}); cosine fallback used"
            prepared.timings.translation_ms = _ms_since(t0)
            if translated:
                prepared.translated_query = translated
                prepared.retrieved = self._retrieve(prepared, translated) or prepared.retrieved
                rerank_text = translated
            else:
                strategy = "cosine_fallback"

        prepared.rerank = self._rerank(prepared, rerank_text)
        if strategy != "off":
            prepared.cross_lingual = True
            prepared.cross_lingual_strategy = strategy

        if strategy == "cosine_fallback":
            # The English-only cross-encoder cannot judge this pair: keep cosine order
            # and gate on cosine similarity; the system prompt handles the rest.
            prepared.context_chunks = prepared.retrieved[: settings.rerank_top_k]
            selected = {c.id for c in prepared.context_chunks}
            for scored in prepared.rerank.scored:
                scored.selected = scored.chunk.id in selected
            too_far = (prepared.best_cosine or 0.0) < settings.cross_lingual_cosine_threshold
            if settings.abstain_below_threshold and too_far:
                prepared.abstained = True
        else:
            prepared.context_chunks = [s.chunk for s in prepared.rerank.selected]
            if settings.abstain_below_threshold and prepared.rerank.below_threshold:
                prepared.abstained = True

        if prepared.abstained:
            prepared.abstention_message = abstention_message(question)
        prepared.context_text = llm.format_context(prepared.context_chunks)
        return prepared

    def stream_answer(self, prepared: PreparedQuery) -> Iterator[str]:
        """Yield answer tokens and record generation timings when the stream ends.

        The answer is always generated for the *original* question (so the reply
        is in the user's language), even when a translated query was used for
        retrieval.
        """
        start = time.perf_counter()
        try:
            if prepared.abstained:
                yield prepared.abstention_message or ""
                return
            if prepared.mode == "standalone":
                messages = llm.build_standalone_messages(prepared.question)
            else:
                answer_language = prepared.query_language or detect_language(prepared.question)
                messages = llm.build_messages(prepared.question, prepared.context_text, answer_language)
            for token in llm.stream_chat(
                messages, self.llm_model, self.temperature, self.chat_fn, self.num_ctx, prepared.llm_usage,
                num_predict=self.num_predict,
            ):
                if prepared.timings.first_token_ms is None:
                    prepared.timings.first_token_ms = _ms_since(start)
                yield token
        finally:
            prepared.timings.generation_ms = 0.0 if prepared.abstained else _ms_since(start)
            prepared.timings.total_s = time.perf_counter() - prepared.started_at

    # -- convenience ------------------------------------------------------- #
    def run(self, question: str, settings: RetrievalSettings | None = None) -> PipelineResult:
        prepared = self.prepare(question, settings)
        answer = "".join(self.stream_answer(prepared))
        return PipelineResult(prepared=prepared, answer=answer)

    def run_standalone(self, question: str) -> PipelineResult:
        """Experiment E5: the same LLM answering without any retrieved context."""
        prepared = PreparedQuery(
            question=question,
            settings=RetrievalSettings(cross_lingual_mode="off"),
            started_at=time.perf_counter(),
            mode="standalone",
        )
        answer = "".join(self.stream_answer(prepared))
        return PipelineResult(prepared=prepared, answer=answer)
