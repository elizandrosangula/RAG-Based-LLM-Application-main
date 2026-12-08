"""Run the controlled experiments of Chapter 6 (E1–E5) and record every answer.

    E1  Baseline                 chunk 1500/100, top-k 10 -> rerank 3, reranking ON
    E2  Chunk size               500, 1000, 1500, 2000 characters (overlap 100)
    E3  Top-k                    5->2, 10->3, 15->5, 20->5
    E4  Reranking                with vs. without cross-encoder (top-10 straight to the LLM)
    E5  RAG vs. standalone LLM   same LLM without any retrieved context
    E6  Progressive ablation beyond the dissertation prototype:
        baseline | + nomic task prefixes | + calibrated gate + cosine fallback
        | + calibrated gate + query translation

E1–E5 reproduce the dissertation prototype: no task prefixes, strict
cross-encoder (cross_lingual_mode="off") and no relevance gate — abstention
only through the system prompt. The gated E6 variants use the thresholds frozen
from the calibration set (``--threshold`` = config.CALIBRATED_CE_THRESHOLD,
``--cross-lingual-cosine-threshold`` = config.CALIBRATED_COSINE_THRESHOLD).
The generator context window is explicit (``--llm-num-ctx``, default
config.LLM_NUM_CTX) and every record stores Ollama's prompt token count, so
truncated prompts (e.g. E4 without reranking, 10 chunks) are detected.
Answers are not capped by default (``--llm-num-predict``), as in run final-v1;
the app caps them at config.LLM_NUM_PREDICT.

Identical configurations shared by several experiments (e.g. the baseline) are
run only once. For every question the script stores the answer, the contexts
sent to the LLM, the retrieval/rerank scores and the per-stage latency, ready
for ``evaluate_ragas.py``.

Outputs (``eval/results/<run_id>/``, ignored by git because they contain
document excerpts):
    manifest.json             configuration, models, library versions, dataset/PDF hashes
    variants/<variant>.json   one record per question
    latency.csv               per-question stage timings
    latency_summary.csv/.md   mean / p95 latency per variant (Section 6.2.6)

A dedicated vector store (default ``eval/results/chroma-eval``) is used, one
collection per chunking configuration (and per embedding mode: with/without
nomic task prefixes), so the main knowledge base is never modified and
vectors computed differently are never mixed.

Re-running with an existing ``--run-id`` resumes it: finished variants are
skipped and ``manifest.json`` is merged (experiments/variants are added, not
replaced).

Example:
    python eval/run_experiments.py --dataset eval/dataset.json --pdf-dir knowledge_base
    python eval/run_experiments.py --dataset eval/dataset.json --pdf-dir knowledge_base --experiments E1 E4 --limit 5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import statistics

import psutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("USE_TF", "0")
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from src import config, ingestion, ollama_manager, reranker, vectorstore  # noqa: E402
from src.llm import LLMError, possibly_truncated  # noqa: E402
from src.pipeline import RAGPipeline, RetrievalSettings  # noqa: E402

CATEGORIES = ["Factual Lookup", "Requirement Queries", "Process/Workflow", "Cross-Document", "Bilingual", "Out-of-Scope"]
DEFAULT_RESULTS_DIR = ROOT / "eval" / "results"


@dataclass(frozen=True)
class Variant:
    chunk_size: int = config.DEFAULT_CHUNK_SIZE
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP
    top_k: int = config.EMBEDDING_TOP_K
    rerank_top_k: int = config.RERANK_TOP_K
    use_reranker: bool = True
    mode: str = "rag"  # "rag" | "standalone"
    use_task_prefixes: bool = False
    cross_lingual_mode: str = "off"  # dissertation prototype: strict cross-encoder
    abstain_below_threshold: bool = False  # dissertation prototype: no relevance gate

    @property
    def key(self) -> str:
        if self.mode == "standalone":
            return "standalone_llm"
        rr = "rerank" if self.use_reranker else "norerank"
        key = f"cs{self.chunk_size}_ov{self.chunk_overlap}_k{self.top_k}_r{self.rerank_top_k}_{rr}"
        if self.use_task_prefixes:
            key += "_tp"
        if self.cross_lingual_mode != "off":
            key += {"cosine_fallback": "_xlcos", "translate": "_xltr"}[self.cross_lingual_mode]
        if self.abstain_below_threshold:
            key += "_gate"
        return key


BASELINE = Variant()
EXPERIMENTS: dict[str, dict] = {
    "E1": {"title": "Baseline", "variants": {"Baseline (1500/100, 10->3, reranking)": BASELINE}},
    "E2": {
        "title": "Chunk size impact",
        "variants": {f"{size} chars": replace(BASELINE, chunk_size=size) for size in (500, 1000, 1500, 2000)},
    },
    "E3": {
        "title": "Top-k impact",
        "variants": {
            f"TK {k}->{r}": replace(BASELINE, top_k=k, rerank_top_k=r) for k, r in ((5, 2), (10, 3), (15, 5), (20, 5))
        },
    },
    "E4": {
        "title": "Reranking impact",
        "variants": {
            "Without reranking (top-10 to LLM)": replace(BASELINE, use_reranker=False),
            "With reranking (10->3)": BASELINE,
        },
    },
    "E5": {
        "title": "RAG vs. standalone LLM",
        "variants": {"Standalone LLM (no RAG)": Variant(mode="standalone"), "RAG (baseline)": BASELINE},
    },
    "E6": {
        "title": "Progressive ablation: prefixes, calibrated gate, cross-lingual handling",
        "variants": {
            "Baseline (= E1)": BASELINE,
            "+ nomic task prefixes": replace(BASELINE, use_task_prefixes=True),
            "+ calibrated gate + cosine fallback": replace(
                BASELINE, use_task_prefixes=True, cross_lingual_mode="cosine_fallback", abstain_below_threshold=True
            ),
            "+ calibrated gate + translate": replace(
                BASELINE, use_task_prefixes=True, cross_lingual_mode="translate", abstain_below_threshold=True
            ),
        },
    },
}


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def load_dataset(path: Path, limit: int | None) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data["questions"] if isinstance(data, dict) else data
    required = {"id", "category", "question", "ground_truth"}
    seen: set[str] = set()
    for q in questions:
        missing = required - q.keys()
        if missing:
            raise SystemExit(f"Question {q.get('id', '?')} is missing fields: {sorted(missing)}")
        if q["id"] in seen:
            raise SystemExit(f"Duplicated question id: {q['id']}")
        seen.add(q["id"])
        if q["question"].strip().startswith("<") or q["ground_truth"].strip().startswith("<"):
            raise SystemExit(f"Question {q['id']} still contains template placeholders. Fill in the dataset first.")
        if q["category"] not in CATEGORIES:
            print(f"Warning: question {q['id']} has non-standard category '{q['category']}'.")
    return questions[:limit] if limit else questions


def ordered_variants(selected: list[str]) -> tuple[list[Variant], dict]:
    """Unique variants for the selected experiments (RAG first, standalone last)."""
    unique: dict[str, Variant] = {}
    mapping: dict[str, dict] = {}
    for exp in selected:
        spec = EXPERIMENTS[exp]
        mapping[exp] = {"title": spec["title"], "variants": {}}
        for label, variant in spec["variants"].items():
            unique.setdefault(variant.key, variant)
            mapping[exp]["variants"][label] = variant.key
    if any(v.mode == "standalone" for v in unique.values()):
        unique.setdefault(BASELINE.key, BASELINE)  # standalone answers are judged against baseline contexts
    variants = sorted(unique.values(), key=lambda v: (v.mode == "standalone", v.key != BASELINE.key, v.key))
    return variants, mapping


def collection_for(client, pdfs: list[Path], variant: Variant, args, cache: dict):
    """(collection, embedder) for the variant's chunking + embedding configuration."""
    key = (variant.chunk_size, variant.chunk_overlap, not args.no_preserve_ids, variant.use_task_prefixes)
    if key in cache:
        return cache[key]
    name = (
        f"eval_cs{variant.chunk_size}_ov{variant.chunk_overlap}"
        + ("_ids" if key[2] else "")
        + ("_tp" if variant.use_task_prefixes else "")
    )
    embedder = vectorstore.OllamaEmbeddingClient(use_task_prefixes=variant.use_task_prefixes)
    collection = vectorstore.get_collection(client, name=name, embedding_function=embedder)
    print(f"\n== Indexing {len(pdfs)} PDF(s) into '{name}'")
    for pdf in pdfs:
        result = ingestion.process_pdf_path(
            pdf,
            chunk_size=variant.chunk_size,
            chunk_overlap=variant.chunk_overlap,
            preserve_ids=not args.no_preserve_ids,
            doc_type=args.doc_type,
            language=args.language,
            version=args.doc_version,
        )
        t0 = time.perf_counter()
        report = vectorstore.upsert_document(collection, result, embedder=embedder)
        print(f"   {pdf.name}: {report.status} ({len(result.chunks)} chunks, {time.perf_counter() - t0:.1f}s)")
    cache[key] = (collection, embedder)
    return cache[key]


def run_variant(variant: Variant, questions: list[dict], pipeline: RAGPipeline, args, baseline: dict) -> list[dict]:
    settings = RetrievalSettings(
        top_k=variant.top_k,
        rerank_top_k=variant.rerank_top_k,
        similarity_threshold=args.threshold,
        use_reranker=variant.use_reranker,
        abstain_below_threshold=variant.abstain_below_threshold and variant.use_reranker,
        cross_lingual_mode=variant.cross_lingual_mode,
        cross_lingual_cosine_threshold=args.cross_lingual_cosine_threshold,
    )
    records = []
    for n, q in enumerate(questions, start=1):
        record = {k: q.get(k) for k in ("id", "category", "language", "question", "ground_truth", "source_document")}
        record["variant"] = variant.key
        try:
            if variant.mode == "standalone":
                result = pipeline.run_standalone(q["question"])
            else:
                result = pipeline.run(q["question"], settings)
            record.update(result.to_record())
            record["error"] = None
        except (LLMError, vectorstore.EmbeddingError) as exc:
            record.update({"answer": "", "contexts": [], "error": str(exc), "timings": {}})
        if variant.mode == "standalone":
            # Faithfulness of the standalone answer is judged against the evidence the
            # baseline RAG retrieved for the same question ("source documentation").
            record["contexts"] = baseline.get(q["id"], {}).get("contexts", [])
            record["contexts_source"] = "baseline_rag"
        total = record.get("timings", {}).get("total_s")
        flag = " ABSTAINED" if record.get("abstained") else ""
        print(f"   [{n}/{len(questions)}] {q['id']} {total if total is not None else 'error'}s{flag}")
        records.append(record)
    return records


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    k = (len(ordered) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def write_latency(run_dir: Path, all_records: dict[str, list[dict]]) -> None:
    stage_fields = ("retrieval_ms", "translation_ms", "rerank_ms", "generation_ms", "first_token_ms", "total_s")
    fields = ["variant", "id", "category", *stage_fields, "abstained", "confidence", "best_score",
              "best_cosine", "cross_lingual_strategy", "error"]
    with (run_dir / "latency.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for key, records in all_records.items():
            for r in records:
                t = r.get("timings") or {}
                writer.writerow({
                    "variant": key, "id": r["id"], "category": r["category"],
                    **{f: t.get(f) for f in stage_fields},
                    "abstained": r.get("abstained"), "confidence": r.get("confidence"),
                    "best_score": r.get("best_score"), "best_cosine": r.get("best_cosine"),
                    "cross_lingual_strategy": r.get("cross_lingual_strategy"), "error": r.get("error"),
                })

    rows = []
    for key, records in all_records.items():
        ok = [r for r in records if r.get("timings") and not r.get("error")]
        totals = [r["timings"]["total_s"] for r in ok]
        if not totals:
            continue
        # Generation statistics only make sense for questions that were actually
        # answered (abstentions skip the LLM and would drag the means to zero).
        answered = [r for r in ok if not r.get("abstained")]

        def mean_of(field: str, subset: list[dict]) -> float:
            values = [r["timings"][field] for r in subset if r["timings"].get(field) is not None]
            return statistics.fmean(values) if values else float("nan")

        # Truncation is recomputed from the stored token counts (prompt + answer vs. num_ctx),
        # so runs recorded with the earlier prompt-only flag are reported consistently.
        usages = [r["llm_usage"] for r in answered if (r.get("llm_usage") or {}).get("prompt_tokens")]
        truncated = sum(
            bool(u.get("possibly_truncated"))
            or possibly_truncated(u["prompt_tokens"], u.get("completion_tokens"), u.get("num_ctx"))
            for u in usages
        ) if usages else None  # None = token counts not stored (reported as n/a)

        answered_total_ms = 1000 * mean_of("total_s", answered)
        gen_share = 100 * mean_of("generation_ms", answered) / answered_total_ms if answered else float("nan")
        rows.append({
            "variant": key,
            "n": len(ok),
            "mean_total_s": round(statistics.fmean(totals), 2),
            "p95_total_s": round(percentile(totals, 0.95), 2),
            "pct_under_10s": round(100 * sum(t < 10 for t in totals) / len(totals), 1),
            "mean_retrieval_ms": round(mean_of("retrieval_ms", ok), 1),
            "mean_translation_ms": round(mean_of("translation_ms", ok), 1),
            "mean_rerank_ms": round(mean_of("rerank_ms", ok), 1),
            "n_answered": len(answered),
            "mean_generation_ms_answered": round(mean_of("generation_ms", answered), 1),
            "mean_first_token_ms_answered": round(mean_of("first_token_ms", answered), 1),
            "generation_share_pct_answered": round(gen_share, 1),
            "abstention_rate_pct": round(100 * (len(ok) - len(answered)) / len(ok), 1),
            "mean_prompt_tokens": round(statistics.fmean(u["prompt_tokens"] for u in usages), 0) if usages else None,
            "possibly_truncated": truncated,
            "errors": len(records) - len(ok),
        })
    if not rows:
        return
    with (run_dir / "latency_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    header = "| " + " | ".join(rows[0]) + " |\n| " + " | ".join("---" for _ in rows[0]) + " |\n"
    body = "".join("| " + " | ".join(str(v) for v in row.values()) + " |\n" for row in rows)
    (run_dir / "latency_summary.md").write_text("# Latency summary\n\n" + header + body, encoding="utf-8")
    print("\n" + header + body)


def merge_manifest(previous: dict | None, current: dict) -> dict:
    """Merge the manifest of a resumed run: keep earlier experiments/variants and record changes."""
    if not previous:
        return current
    merged = dict(current)
    merged["created_at"] = previous.get("created_at", current["created_at"])
    merged["updated_at"] = current["created_at"]
    merged["experiments"] = {**previous.get("experiments", {}), **current["experiments"]}
    merged["variants"] = {**previous.get("variants", {}), **current["variants"]}
    history = list(previous.get("settings_history", []))
    if previous.get("settings") and previous["settings"] != current["settings"]:
        history.append({"until": merged["updated_at"], "settings": previous["settings"]})
        print("Warning: settings differ from the earlier part of this run; see manifest 'settings_history'.")
    if previous.get("dataset", {}).get("sha256") not in (None, current["dataset"]["sha256"]):
        print("Warning: the dataset changed since the earlier part of this run.")
    if history:
        merged["settings_history"] = history
    return merged


def load_all_records(run_dir: Path) -> dict[str, list[dict]]:
    """Records of every variant saved in the run (including earlier invocations)."""
    records = {}
    for path in sorted((run_dir / "variants").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        records[payload["variant"]["key"]] = payload["records"]
    return records


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, type=Path, help="evaluation dataset JSON (see dataset_template.json)")
    parser.add_argument("--pdf-dir", required=True, type=Path, help="folder with the PDFs of the corpus")
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--run-id", help="reuse/resume an existing run folder (default: timestamp)")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_RESULTS_DIR / "chroma-eval")
    parser.add_argument("--limit", type=int, help="only the first N questions (quick smoke runs)")
    parser.add_argument(
        "--threshold", type=float, default=config.CALIBRATED_CE_THRESHOLD,
        help="cross-encoder gate τ_CE used by the gated variants (frozen from calibration)",
    )
    parser.add_argument(
        "--cross-lingual-cosine-threshold", type=float, default=config.CALIBRATED_COSINE_THRESHOLD,
        help="cosine gate τ_cos used by the gated cosine_fallback variant (frozen from calibration)",
    )
    parser.add_argument("--no-preserve-ids", action="store_true", help="plain recursive chunking (thesis Strategy A)")
    parser.add_argument("--llm-num-ctx", type=int, default=config.LLM_NUM_CTX, help="generator context window (tokens)")
    parser.add_argument(
        "--llm-num-predict", type=int, default=None,
        help="cap on answer tokens (default: no cap, as in run final-v1; the app uses config.LLM_NUM_PREDICT)",
    )
    parser.add_argument("--doc-type", default=config.DEFAULT_DOC_TYPE)
    parser.add_argument("--language", default=config.DEFAULT_LANGUAGE)
    parser.add_argument("--doc-version", default=config.DEFAULT_VERSION, help="version metadata for the PDFs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    questions = load_dataset(args.dataset, args.limit)
    pdfs = sorted(p for p in args.pdf_dir.iterdir() if p.suffix.lower() == ".pdf") if args.pdf_dir.is_dir() else []
    if not pdfs:
        print(f"No PDFs found in {args.pdf_dir}", file=sys.stderr)
        return 2

    status = ollama_manager.ensure_ollama_running()
    if not status.ready:
        print(f"Ollama not ready (missing: {', '.join(status.missing_models) or 'server'}).", file=sys.stderr)
        return 3

    variants, mapping = ordered_variants(args.experiments)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = args.output_dir / run_id
    (run_dir / "variants").mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"path": str(args.dataset), "sha256": sha256_file(args.dataset), "n_questions": len(questions)},
        "corpus": [{"file": p.name, "sha256": sha256_file(p)} for p in pdfs],
        "models": {
            "llm": config.LLM_MODEL,
            "temperature": config.LLM_TEMPERATURE,
            "embedding": config.EMBEDDING_MODEL,
            "reranker": config.RERANK_MODEL_HF_ID,
            "reranker_origin": reranker.model_origin(),
            "llm_num_ctx": args.llm_num_ctx,
            "llm_num_predict": args.llm_num_predict,
        },
        "gate_thresholds": {
            "tau_ce": args.threshold,
            "tau_cos": args.cross_lingual_cosine_threshold,
            "policy": config.CALIBRATION_POLICY,
            "calibration_run": config.CALIBRATION_RUN,
            "applies_to": [v.key for v in variants if v.abstain_below_threshold],
        },
        "settings": {
            "similarity_threshold": args.threshold,
            "gate": "per variant (Variant.abstain_below_threshold)",
            "cross_lingual_cosine_threshold": args.cross_lingual_cosine_threshold,
            "preserve_ids": not args.no_preserve_ids,
            "doc_metadata": {"doc_type": args.doc_type, "language": args.language, "version": args.doc_version},
        },
        "experiments": mapping,
        "variants": {v.key: asdict(v) for v in variants},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "cpu_cores_logical": psutil.cpu_count(logical=True),
            "cpu_cores_physical": psutil.cpu_count(logical=False),
            "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 1),
            "ram_available_gb_at_start": round(psutil.virtual_memory().available / 1e9, 1),
            "ollama_env": {k: os.environ.get(k) for k in ("OLLAMA_MAX_LOADED_MODELS", "OLLAMA_KEEP_ALIVE")},
            **{pkg: package_version(pkg) for pkg in ("chromadb", "sentence-transformers", "ollama", "torch", "PyMuPDF")},
        },
    }
    manifest_path = run_dir / "manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    manifest = merge_manifest(previous, manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    client = vectorstore.get_client(args.db_path)
    collections: dict = {}
    baseline_by_id: dict[str, dict] = {}
    wanted_ids = {q["id"] for q in questions}

    for variant in variants:
        out_file = run_dir / "variants" / f"{variant.key}.json"
        if out_file.exists():
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            if {r["id"] for r in saved["records"]} >= wanted_ids:
                print(f"\n== {variant.key}: already done, skipping")
                if variant.key == BASELINE.key:
                    baseline_by_id = {r["id"]: r for r in saved["records"]}
                continue

        print(f"\n== Variant {variant.key}")
        if variant.mode == "standalone":
            pipeline = RAGPipeline(collection=None, num_ctx=args.llm_num_ctx, num_predict=args.llm_num_predict)
        else:
            collection, embedder = collection_for(client, pdfs, variant, args, collections)
            # Loaded lazily (and cached) only when a variant that needs it actually runs.
            model = reranker.get_cross_encoder() if variant.use_reranker else None
            pipeline = RAGPipeline(
                collection, reranker_model=model, embedder=embedder,
                num_ctx=args.llm_num_ctx, num_predict=args.llm_num_predict,
            )
        records = run_variant(variant, questions, pipeline, args, baseline_by_id)
        out_file.write_text(
            json.dumps({"variant": {"key": variant.key, **asdict(variant)}, "records": records}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if variant.key == BASELINE.key:
            baseline_by_id = {r["id"]: r for r in records}

    write_latency(run_dir, load_all_records(run_dir))
    print(f"\nDone. Results in {run_dir}")
    print(f"Next: python eval/evaluate_ragas.py --run-dir {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
