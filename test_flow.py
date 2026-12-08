"""End-to-end smoke test of the RAG flow without the Streamlit UI.

Runs the same ``src`` modules used by the app:
  1. load and chunk a PDF (PyMuPDF + chunking strategy)
  2. index the chunks (local nomic-embed-text embeddings, ChromaDB)
  3. retrieve the top-k chunks (cosine)
  4. rerank them with the cross-encoder (sigmoid scores, threshold)
  5. generate the answer with the local LLM (temperature 0.1)

By default a *temporary* vector store is used and deleted at the end, so the
main ``data-rag-chroma`` knowledge base is never modified.

Examples:
    python test_flow.py --pdf knowledge_base/my_doc.pdf --question "What database does the BackOffice use?"
    python test_flow.py --pdf my_doc.pdf --question "Quais são os requisitos?" --chunk-size 1000 --output result.md
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
for stream in (sys.stdout, sys.stderr):  # Windows console: print non-ASCII safely
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

from src import config, ingestion, ollama_manager, reranker, vectorstore  # noqa: E402
from src.pipeline import RAGPipeline, RetrievalSettings  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", required=True, type=Path, help="PDF file to index")
    parser.add_argument("--question", required=True, help="question to ask")
    parser.add_argument("--db-path", type=Path, help="vector store directory (default: temporary, deleted at the end)")
    parser.add_argument("--keep-db", action="store_true", help="do not delete the temporary vector store")
    parser.add_argument("--chunk-size", type=int, default=config.DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=config.DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--no-preserve-ids", action="store_true", help="plain recursive chunking")
    parser.add_argument("--top-k", type=int, default=config.EMBEDDING_TOP_K)
    parser.add_argument("--rerank-top-k", type=int, default=config.RERANK_TOP_K)
    parser.add_argument("--threshold", type=float, default=config.SIMILARITY_THRESHOLD)
    parser.add_argument("--no-rerank", action="store_true", help="send the top-k chunks directly to the LLM")
    parser.add_argument("--cross-lingual-mode", choices=config.CROSS_LINGUAL_MODES, default=config.DEFAULT_CROSS_LINGUAL_MODE)
    parser.add_argument("--task-prefixes", action="store_true", help="nomic-embed-text search_document/search_query prefixes")
    parser.add_argument("--output", type=Path, help="optional Markdown report (contains document excerpts!)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.pdf.is_file():
        print(f"PDF not found: {args.pdf}", file=sys.stderr)
        return 2

    status = ollama_manager.ensure_ollama_running()
    if not status.ready:
        print(f"Ollama not ready (missing: {', '.join(status.missing_models) or 'server'}).", file=sys.stderr)
        return 3

    temporary = args.db_path is None
    db_path = Path(tempfile.mkdtemp(prefix="rag-test-flow-")) if temporary else args.db_path
    t0 = time.perf_counter()
    client = None
    try:
        client = vectorstore.get_client(db_path)
        embedder = vectorstore.OllamaEmbeddingClient(use_task_prefixes=args.task_prefixes)
        collection = vectorstore.get_collection(client, name="test-flow", embedding_function=embedder)

        print(f"[1/5] Loading and chunking {args.pdf.name} ...")
        result = ingestion.process_pdf_path(
            args.pdf,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            preserve_ids=not args.no_preserve_ids,
        )
        print(f"      {result.n_pages} pages -> {len(result.chunks)} chunks (strategy: {result.strategy}, "
              f"{len(result.identifiers)} identifiers)")

        print("[2/5] Indexing (local embeddings) ...")
        report = vectorstore.upsert_document(collection, result, embedder=embedder)
        print(f"      {report.status}: {report.chunks_added} chunks in {time.perf_counter() - t0:.1f}s")

        settings = RetrievalSettings(
            top_k=args.top_k,
            rerank_top_k=args.rerank_top_k,
            similarity_threshold=args.threshold,
            use_reranker=not args.no_rerank,
            abstain_below_threshold=not args.no_rerank,
            cross_lingual_mode=args.cross_lingual_mode,
        )
        model = None if args.no_rerank else reranker.get_cross_encoder()
        pipeline = RAGPipeline(collection, reranker_model=model, embedder=embedder)

        print(f"[3/5] Retrieving top-{settings.top_k} for: {args.question!r}")
        print("[4/5] Reranking ..." if model else "[4/5] Reranking disabled")
        prepared = pipeline.prepare(args.question, settings)
        for chunk in prepared.retrieved:
            print(f"      - {chunk.id}  distance={chunk.distance:.3f}")
        if prepared.rerank:
            print(f"      Top {settings.rerank_top_k} after rerank (sigmoid score):")
            for scored in prepared.rerank.selected:
                print(f"      * {scored.chunk.id}  score={scored.score:.3f}  logit={scored.logit:.3f}")

        print(f"[5/5] Generating with {config.LLM_MODEL} (temperature {config.LLM_TEMPERATURE}) ...\n")
        pieces = []
        for token in pipeline.stream_answer(prepared):
            pieces.append(token)
            print(token, end="", flush=True)
        answer = "".join(pieces)
        timings = prepared.timings.to_dict()
        print("\n")
        print(f"Confidence: {prepared.confidence}  (best score: {prepared.best_score})  abstained: {prepared.abstained}")
        if prepared.cross_lingual:
            print(f"Cross-lingual {prepared.query_language}->{prepared.docs_language}: {prepared.cross_lingual_strategy}"
                  f"  translated query: {prepared.translated_query!r}  best cosine: {prepared.best_cosine:.3f}")
        print(f"Timings: {timings}")

        if args.output:
            lines = [
                "# RAG flow result\n",
                f"**Question:** {args.question}\n",
                f"**Model:** {config.LLM_MODEL} | **Confidence:** {prepared.confidence} | **Timings:** {timings}\n",
                f"## Answer\n\n{answer}\n",
                "## Context sent to the LLM\n",
                f"```\n{prepared.context_text}\n```\n",
            ]
            args.output.write_text("\n".join(lines), encoding="utf-8")
            print(f"Report written to {args.output} (contains document excerpts: do not commit).")
        return 0
    finally:
        if temporary and not args.keep_db:
            del client
            gc.collect()
            shutil.rmtree(db_path, ignore_errors=True)
        elif temporary:
            print(f"Temporary vector store kept at {db_path}")


if __name__ == "__main__":
    sys.exit(main())
