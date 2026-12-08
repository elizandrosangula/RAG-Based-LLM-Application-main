"""Centralised configuration (C4 L3 "Configuration Manager", RNF-08).

Every tunable value of the pipeline lives here so that the Streamlit UI, the
evaluation scripts and the unit tests share exactly the same defaults.
Defaults mirror Tables 4.7, 4.9 and 5.2 of the dissertation.

A few values can be overridden through environment variables (useful for
evaluation runs and tests that must not touch the main vector store):

- ``RAG_VECTOR_DB_PATH``     path of the persistent ChromaDB directory
- ``RAG_OLLAMA_URL``         base URL of the local Ollama server
- ``RAG_AUTO_START_OLLAMA``  "0" disables automatic ``ollama serve``
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- #
# Models (100% local, served by Ollama on localhost)                          #
# --------------------------------------------------------------------------- #
LLM_MODEL = "llama3.2:3b"
LLM_DISPLAY_NAME = "LLaMA 3.2:3b"
EMBEDDING_MODEL = "nomic-embed-text:latest"
EMBEDDING_DIMENSIONS = 768
LLM_TEMPERATURE = 0.1
# Context window of the generator. 4096 = default of the local Ollama server
# (OLLAMA_CONTEXT_LENGTH), made explicit so runs are reproducible and prompt
# truncation can be detected (prompt_eval_count reaching num_ctx).
LLM_NUM_CTX = 4096
# Cap on generated tokens (Ollama num_predict), added after run final-v1: there,
# one answer fell into a repetition loop at temperature 0.1 (Q21, chunk size 2000:
# 4713 tokens, 444 s). Normal answers use well under 1024 tokens. None = no cap.
# The evaluation runner keeps no cap by default (--llm-num-predict), as in final-v1.
LLM_NUM_PREDICT: int | None = 1024
# Query translation (cross-lingual "translate" mode) only needs one short line.
TRANSLATION_NUM_PREDICT = 128

# nomic-embed-text task prefixes ("search_document: " / "search_query: "). On in the
# app since run final-v1 (E6); the evaluation variants set it explicitly (off for the
# dissertation baseline E1–E5). Vectors computed with and without prefixes must
# never be mixed in a collection: the app warns when the index does not match.
USE_TASK_PREFIXES = True
NOMIC_DOCUMENT_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "

OLLAMA_BASE_URL = os.environ.get("RAG_OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_EMBEDDINGS_URL = f"{OLLAMA_BASE_URL}/api/embeddings"
OLLAMA_TIMEOUT_S = 120.0
AUTO_START_OLLAMA = os.environ.get("RAG_AUTO_START_OLLAMA", "1") != "0"

# --------------------------------------------------------------------------- #
# Cross-encoder reranker                                                      #
# --------------------------------------------------------------------------- #
RERANK_MODEL_LOCAL_DIR = BASE_DIR / "ms-marco-MiniLM-L-6-v2"
RERANK_MODEL_HF_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# --------------------------------------------------------------------------- #
# Vector store                                                                #
# --------------------------------------------------------------------------- #
VECTOR_DB_PATH = Path(os.environ.get("RAG_VECTOR_DB_PATH", BASE_DIR / "data-rag-chroma"))
COLLECTION_NAME = "rag-app"
HNSW_SPACE = "cosine"
# HNSW search / construction breadth. ChromaDB 0.5 searches with hnsw:search_ef = 10
# unless the collection sets it (hnswlib then uses ef = max(search_ef, k)), which made
# the top-k approximate in run final-v1 (eval/retrieval_diagnostics.py). The values are
# fixed when a collection is created: an existing index must be cleared and rebuilt.
HNSW_SEARCH_EF = 100
HNSW_CONSTRUCTION_EF = 200
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"

# --------------------------------------------------------------------------- #
# Ingestion (Table 4.7)                                                       #
# --------------------------------------------------------------------------- #
DEFAULT_CHUNK_SIZE = 1500
DEFAULT_CHUNK_OVERLAP = 100
CHUNK_SEPARATORS = ["\n\n", "\n", ".", "?", "!", " ", ""]
PREPARED_DOC_PREFIX = "RAG"  # files named RAG* use delimiter-based chunking
PREPARED_DOC_DELIMITER = "$"

# --------------------------------------------------------------------------- #
# Retrieval (Table 4.9)                                                       #
# --------------------------------------------------------------------------- #
EMBEDDING_TOP_K = 10
RERANK_TOP_K = 3
# Relevance thresholds calibrated on eval/calibration_set.json (disjoint from the
# evaluation set) with the "zero-far" policy — zero false abstentions on the
# calibration set, maximum off-domain blocking, middle of the margin
# (run calibration_20261205-091622):
#   τ_CE  = 0.30 without task prefixes (dissertation prototype)
#   τ_CE  = 0.35 with task prefixes (in-scope ≥ 0.528; blocks 4/5 off-domain OOS, 0/8 false abstentions)
#   τ_cos = 0.55 with task prefixes (in-scope ≥ 0.561 vs. off-domain OOS ≤ 0.534)
# The prefixed values are also used by the gated ("_gate") variants of experiment E6.
CALIBRATED_CE_THRESHOLD_NO_PREFIXES = 0.30
CALIBRATED_CE_THRESHOLD = 0.35
CALIBRATED_COSINE_THRESHOLD = 0.55
CALIBRATION_POLICY = "zero-far"
CALIBRATION_RUN = "calibration_20261205-091622"
# App defaults: minimum calibrated cross-encoder relevance (sigmoid of the logit)
# of the best chunk, for the app's embedding setting.
SIMILARITY_THRESHOLD = CALIBRATED_CE_THRESHOLD if USE_TASK_PREFIXES else CALIBRATED_CE_THRESHOLD_NO_PREFIXES
CONFIDENCE_HIGH = 0.75
CONFIDENCE_MEDIUM = 0.45

# Cross-lingual handling. ms-marco-MiniLM-L-6-v2 is English-only and scores
# valid EN<->PT pairs near 0, so the relevance threshold would wrongly abstain.
#   off              strict behaviour (dissertation baseline, E1–E5)
#   cosine_fallback  query and documents in different languages: select and gate
#                    by cosine similarity instead of the cross-encoder
#   translate        translate the query locally (same LLM) for retrieval and
#                    reranking; the answer is still generated for the original query
CROSS_LINGUAL_MODES = ("cosine_fallback", "translate", "off")
DEFAULT_CROSS_LINGUAL_MODE = "cosine_fallback"
# Calibrated with task prefixes only; 0.45 is a conservative value without them.
CROSS_LINGUAL_COSINE_THRESHOLD = CALIBRATED_COSINE_THRESHOLD if USE_TASK_PREFIXES else 0.45
# Relevance gate ("Abstain below threshold" in the sidebar): off by default since
# run final-v1 — in E6 the system prompt alone refused every out-of-scope question.
DEFAULT_ABSTAIN_BELOW_THRESHOLD = False

# --------------------------------------------------------------------------- #
# Metadata vocabularies (RF-ING06 / RF-RET03)                                 #
# --------------------------------------------------------------------------- #
FILTER_ALL = "All"
DOC_TYPES = ["Caderno de Encargos", "Especificação Técnica", "Manual do Utilizador", "Outro"]
LANGUAGES = ["Português", "English", "PT+EN"]
VERSIONS = ["N/A", "R1", "R2", "R3", "R4", "R5", "R6"]
DEFAULT_DOC_TYPE = "Outro"
DEFAULT_LANGUAGE = "Português"
DEFAULT_VERSION = "N/A"

# --------------------------------------------------------------------------- #
# Prompts (Table 4.8 — anti-hallucination rules)                              #
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You are an AI assistant for internal technical documentation.
You answer **strictly and only** from the numbered context passages given in the user message.

## Rules
1. Use ONLY the information in the context. Never use external knowledge, assumptions or invented details.
2. If the context does not contain the answer, say so explicitly (for example "The provided documents do not contain this information." or "Os documentos fornecidos não contêm esta informação.") and do not guess.
3. If the question is unrelated to the documents, state that it is outside the scope of the documentation.
4. Cite the passages you used with their number, e.g. [1] or [2], and end with a short "Sources" line listing document name and page for each cited passage.
5. Keep identifiers such as [REQ042] or ENT01 exactly as written in the context.

## Format
- Reply in the same language as the question (Portuguese or English).
- Use short paragraphs and Markdown bullet points when listing items.
"""

# Used only by evaluation experiment E5 (standalone LLM, no retrieval).
STANDALONE_SYSTEM_PROMPT = """You are a helpful AI assistant. Answer the user's question.
Reply in the same language as the question."""


def normalize_filename(name: str) -> str:
    """Return the canonical identifier of a document file name.

    This is the single normalisation used everywhere (UI, vector store IDs,
    evaluation and tests), so the same file always maps to the same
    ``source_file`` and chunk IDs (RF-ING05).

    - drops any directory part;
    - removes diacritics ("Técnica" -> "Tecnica");
    - replaces every run of non-alphanumeric characters with a single "_".

    >>> normalize_filename("14.2-TecnologiasReferenciaJustica_v2.pdf")
    '14_2_TecnologiasReferenciaJustica_v2_pdf'
    """
    base = re.split(r"[\\/]", str(name))[-1].strip()
    ascii_name = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode("ascii")
    safe = re.sub(r"[^A-Za-z0-9]+", "_", ascii_name).strip("_")
    return safe or "document"
