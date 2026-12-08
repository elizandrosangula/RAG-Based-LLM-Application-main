"""Vector-search diagnostic: recall@k of the stored retrieval against exact cosine search.

ChromaDB 0.5.x searches its HNSW index with ``hnsw:search_ef = 10`` unless the
collection sets another value, and hnswlib searches with ef = max(search_ef, k):
the top-k is approximate and may differ between runs over the same index. For
every RAG variant of a run, this script recomputes the exact top-k by brute force
over the chunk embeddings of the variant's collection and compares it with the
``retrieved_ids`` the pipeline actually used. Only the query embeddings are
computed (nomic-embed-text through Ollama); no LLM and no judge are called.

With ``--rerank-check`` it also reranks the exact top-k with the same
cross-encoder and counts the questions whose top-r context (the passages given to
the LLM) would change. This applies to reranked variants without cross-lingual
handling. As a sanity check, it first reranks the stored candidates and verifies
that the stored top-r is recovered.

Use a *copy* of the evaluation store while another process may be using it.

    python eval/retrieval_diagnostics.py --run-dir eval/results/final-v1 [--db-path <copy>] [--rerank-check]

Writes <run>/retrieval_recall.json and <run>/retrieval_recall.md; the RAGAS
report (evaluate_ragas.py) appends the markdown table when it exists.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("USE_TF", "0")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from src import reranker, vectorstore  # noqa: E402

CHROMA_DEFAULT_SEARCH_EF = 10  # ChromaDB 0.5.x, when the collection metadata does not set hnsw:search_ef
DEFAULT_DB = ROOT / "eval" / "results" / "chroma-eval"


def collection_name(variant: dict, preserve_ids: bool = True) -> str:
    """Evaluation collection of a variant (same naming as run_experiments.collection_for)."""
    return (
        f"eval_cs{variant['chunk_size']}_ov{variant['chunk_overlap']}"
        + ("_ids" if preserve_ids else "")
        + ("_tp" if variant.get("use_task_prefixes") else "")
    )


def unit_rows(matrix: Any) -> np.ndarray:
    values = np.asarray(matrix, dtype=float)
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def exact_top_k(unit_matrix: np.ndarray, ids: list[str], query: Any, k: int) -> tuple[list[str], list[float]]:
    """Brute-force cosine top-k: (ids, cosine distances), closest first."""
    sims = unit_matrix @ unit_rows(query)
    order = np.argsort(-sims, kind="stable")[:k]
    return [ids[i] for i in order], [float(1.0 - sims[i]) for i in order]


def recall_at_k(retrieved: list[str], exact: list[str]) -> float:
    """Share of the exact top-k that the search actually returned."""
    return len(set(retrieved) & set(exact)) / len(exact) if exact else math.nan


def diagnose_variant(
    records: list[dict],
    variant: dict,
    index: dict,
    embed_query: Callable[[str], list[float]],
    cross_encoder: Any | None = None,
) -> dict:
    """Per-question and summary diagnostic of one variant against its collection ``index``.

    ``index``: {"ids", "unit" (normalised embeddings), "docs", "metas", "search_ef"}.
    """
    ids, position = index["ids"], {cid: i for i, cid in enumerate(index["ids"])}
    k = min(variant["top_k"], len(ids))
    check = (
        cross_encoder is not None
        and variant.get("use_reranker")
        and variant.get("cross_lingual_mode", "off") == "off"
    )

    def chunks(cids: list[str]) -> list[vectorstore.RetrievedChunk]:
        return [
            vectorstore.RetrievedChunk(id=c, text=index["docs"][position[c]], metadata=index["metas"][position[c]] or {})
            for c in cids
        ]

    def top_r(question: str, cids: list[str]) -> list[str]:
        result = reranker.rerank(cross_encoder, question, chunks(cids), top_k=variant["rerank_top_k"])
        return [s.chunk.id for s in result.selected]

    rows = []
    for record in records:
        retrieved = record.get("retrieved_ids") or []
        if record.get("error") or not retrieved:
            continue
        # translate mode searched with the translated question (see RAGPipeline.prepare)
        text = record.get("translated_query") or record["question"]
        exact, exact_dist = exact_top_k(index["unit"], ids, embed_query(text), k)
        stored_dist = dict(zip(retrieved, record.get("retrieved_distances") or []))
        common = [(stored_dist[c], d) for c, d in zip(exact, exact_dist) if c in stored_dist]
        row = {
            "id": record["id"],
            "recall": recall_at_k(retrieved, exact),
            "exact_top3_missed": not set(exact[:3]) <= set(retrieved),
            "max_distance_gap": max((abs(a - b) for a, b in common), default=math.nan),
            "retrieved": retrieved,
            "exact": exact,
        }
        if check:
            stored_context = set(record.get("context_ids") or [])
            exact_context = top_r(record["question"], exact)
            row.update(
                context_reproduced=set(top_r(record["question"], retrieved)) == stored_context,
                context_exact=exact_context,
                context_changed=set(exact_context) != stored_context,
            )
        rows.append(row)

    recalls = np.array([r["recall"] for r in rows], dtype=float)
    gaps = [r["max_distance_gap"] for r in rows if not math.isnan(r["max_distance_gap"])]
    summary = {
        "chunks": len(ids),
        "k": k,
        "search_ef": index["search_ef"],
        "effective_ef": max(index["search_ef"], k),
        "n": len(rows),
        "recall_mean": round(float(recalls.mean()), 3) if len(rows) else None,
        "recall_min": round(float(recalls.min()), 3) if len(rows) else None,
        "exact_sets": int((recalls == 1).sum()),
        "exact_top3_missed": sum(r["exact_top3_missed"] for r in rows),
        "max_distance_gap": max(gaps) if gaps else None,
    }
    if check:
        summary["context_changed"] = sum(r["context_changed"] for r in rows)
        summary["context_reproduced"] = sum(r["context_reproduced"] for r in rows)
    return {"summary": summary, "questions": rows}


def load_index(collection: Any) -> dict:
    data = collection.get(include=["embeddings", "documents", "metadatas"])
    return {
        "ids": list(data["ids"]),
        "unit": unit_rows(data["embeddings"]),
        "docs": list(data["documents"]),
        "metas": list(data["metadatas"]),
        "search_ef": int((collection.metadata or {}).get("hnsw:search_ef", CHROMA_DEFAULT_SEARCH_EF)),
    }


def markdown(results: dict[str, dict]) -> str:
    lines = [
        "## Vector search vs. exact search (diagnostic, no judge)",
        "",
        "- Exact = brute-force cosine over every chunk embedding of the variant's collection. The stored "
        "search used ChromaDB's HNSW index, which hnswlib searches with ef = max(`hnsw:search_ef`, k).",
        "- ChromaDB 0.5 first keeps new vectors in an exact (brute-force) buffer and moves them to the HNSW "
        "index in batches of `hnsw:batch_size` (default 100): a collection with fewer chunks is searched "
        "exactly, and in larger ones the last partial batch is too.",
        "- Recall@k = share of the exact top-k returned by the stored search (min over questions in brackets). "
        "Max |Δd| = largest gap between stored and recomputed cosine distances of the chunks found by both "
        "(≈ 0: the query embeddings were reproduced).",
        "- Top-r context changed: reranking the exact top-k with the same cross-encoder would change the passages "
        "given to the LLM (reranked variants without cross-lingual handling; reproduced = stored top-r recovered "
        "from the stored candidates).",
        "",
        "| Variant | Chunks | k | ef (effective) | Recall@k vs exact | Exact top-k sets | Exact top-3 missed "
        "| Max abs Δd | Top-r context changed (reproduced) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for key, result in results.items():
        s = result["summary"]
        changed = (
            f"{s['context_changed']}/{s['n']} ({s['context_reproduced']}/{s['n']})" if "context_changed" in s else "—"
        )
        gap = "—" if s["max_distance_gap"] is None else f"{s['max_distance_gap']:.1e}"
        lines.append(
            f"| {key} | {s['chunks']} | {s['k']} | {s['search_ef']} ({s['effective_ef']}) | "
            f"{s['recall_mean']:.3f} ({s['recall_min']:.1f}) | {s['exact_sets']}/{s['n']} | "
            f"{s['exact_top3_missed']}/{s['n']} | {gap} | {changed} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path, help="folder created by run_experiments.py")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB, help="evaluation vector store (or a copy)")
    parser.add_argument("--variants", nargs="+", help="only these variant keys")
    parser.add_argument("--rerank-check", action="store_true", help="also rerank the exact top-k (cross-encoder)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    preserve_ids = manifest.get("settings", {}).get("preserve_ids", True)
    client = vectorstore.get_client(args.db_path)
    existing = {c if isinstance(c, str) else c.name for c in client.list_collections()}
    cross_encoder = reranker.get_cross_encoder() if args.rerank_check else None
    embedders: dict[bool, vectorstore.OllamaEmbeddingClient] = {}
    cache: dict[tuple[bool, str], list[float]] = {}
    indexes: dict[str, dict] = {}
    results: dict[str, dict] = {}
    for path in sorted((args.run_dir / "variants").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        variant = payload["variant"]
        key = variant["key"]
        if variant["mode"] != "rag" or (args.variants and key not in args.variants):
            continue
        name = collection_name(variant, preserve_ids)
        if name not in existing:  # never create an empty collection by mistake
            print(f"== {key}: collection '{name}' not found in {args.db_path}, skipped", file=sys.stderr)
            continue
        prefixes = bool(variant.get("use_task_prefixes"))
        embedder = embedders.setdefault(prefixes, vectorstore.OllamaEmbeddingClient(use_task_prefixes=prefixes))
        if name not in indexes:
            indexes[name] = load_index(vectorstore.get_collection(client, name, embedder))

        def embed(text: str, prefixes: bool = prefixes, embedder: Any = embedder) -> list[float]:
            if (prefixes, text) not in cache:  # same 40 questions across variants: embed once
                cache[(prefixes, text)] = embedder.embed_query(text)
            return cache[(prefixes, text)]

        result = diagnose_variant(payload["records"], variant, indexes[name], embed, cross_encoder)
        result["summary"]["collection"] = name
        results[key] = result
        print(f"== {key}: {json.dumps(result['summary'])}")

    if not results:
        print("No variant diagnosed.", file=sys.stderr)
        return 1
    (args.run_dir / "retrieval_recall.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.run_dir / "retrieval_recall.md").write_text(markdown(results), encoding="utf-8")
    print("\n" + markdown(results))
    print(f"Written: {args.run_dir / 'retrieval_recall.md'} and retrieval_recall.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
