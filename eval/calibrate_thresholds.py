"""Calibrate the abstention thresholds before the final evaluation (step 0).

Retrieval only — no LLM call: for every question of the dataset the script runs
``pipeline.prepare()`` (embedding -> top-k cosine -> cross-encoder) and records
the best calibrated cross-encoder score (``best_score``) and the best cosine
similarity (``best_cosine``), with and without nomic task prefixes.

Two regimes are calibrated separately:

- Regime A (monolingual, question and documents in the same language):
  sweep ``tau_ce`` over ``best_score`` — in-scope vs. Out-of-Scope questions.
- Regime B (cross-lingual, e.g. English question over Portuguese documents):
  sweep ``tau_cos`` over ``best_cosine`` — the English-only cross-encoder is
  not meaningful there (``cosine_fallback`` mode).

Out-of-Scope questions can be typed with ``"oos_type": "off_domain" | "in_domain"``
(or categories "Out-of-Scope (Off-Domain)" / "Out-of-Scope (In-Domain)"):

- Layer 1 (optimised): in-scope vs. off-domain OOS — the real target of a
  topical-relevance gate. For each threshold: OOS abstention accuracy, in-scope
  false-abstention rate (FAR) and balanced accuracy = ((1 - FAR) + OOS acc.) / 2.
  Selection policy (``--policy``):
    zero-far (default)  lowest FAR (zero when achievable), then maximum off-domain
                        blocking, then the middle of the tied range. Rationale: the
                        system prompt is a second abstention layer, so wrongly
                        refusing a valid question costs more than letting an
                        off-domain question reach the LLM.
    max-balanced        maximum balanced accuracy, ties -> lowest FAR -> middle.
  Leave-one-out validation re-selects the threshold (same policy) without each
  question and predicts that question.
- Layer 2 (diagnostic only): in-domain OOS questions (on-topic but unanswerable)
  are reported separately with the share blocked at the selected threshold —
  they are expected to pass the gate and to be refused by the system prompt.
OOS questions without a type are treated as off-domain.

Use a calibration set disjoint from the evaluation dataset (no data leakage).

Outputs (ignored by git): eval/results/calibration_<timestamp>.md, .csv
(per-question scores) and _sweep.csv. The vector collections are the same as
``run_experiments.py`` (same --db-path), so the final evaluation reuses them.

Example:
    python eval/calibrate_thresholds.py --dataset eval/calibration_set.json --pdf-dir knowledge_base
    # recompute thresholds from saved scores (no Ollama needed, deterministic):
    python eval/calibrate_thresholds.py --scores-csv eval/results/calibration_<timestamp>.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (ROOT, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
os.environ.setdefault("USE_TF", "0")

from src import config, ollama_manager, reranker  # noqa: E402
from src.pipeline import RAGPipeline, RetrievalSettings  # noqa: E402

OUT_OF_SCOPE = "Out-of-Scope"
DEFAULT_RESULTS_DIR = ROOT / "eval" / "results"
OFF_DOMAIN, IN_DOMAIN = "off_domain", "in_domain"


def is_out_of_scope(question: dict) -> bool:
    return str(question.get("category", "")).startswith(OUT_OF_SCOPE)


def oos_type(question: dict) -> str | None:
    """off_domain / in_domain for OOS questions (untyped OOS -> off_domain), None otherwise."""
    if not is_out_of_scope(question):
        return None
    explicit = question.get("oos_type")
    if explicit in (OFF_DOMAIN, IN_DOMAIN):
        return explicit
    return IN_DOMAIN if "in-domain" in question["category"].lower() else OFF_DOMAIN


def load_questions(path: Path) -> list[dict]:
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data["questions"] if isinstance(data, dict) else data
    ids = [q.get("id") for q in questions]
    if len(set(ids)) != len(ids) or any(not q.get("question") for q in questions):
        raise SystemExit(f"{path}: every question needs a unique id and a question text.")
    return questions


def frange(start: float, stop: float, step: float) -> list[float]:
    """Inclusive grid that never exceeds ``stop`` (0.25..0.80 step 0.02 ends at 0.79)."""
    count = math.floor((stop - start) / step + 1e-9)
    return [round(start + i * step, 4) for i in range(count + 1)]


CE_GRID = frange(0.05, 0.90, 0.05)
COS_GRID = frange(0.25, 0.80, 0.02)


# --------------------------------------------------------------------------- #
# Pure calibration logic (unit tested)                                        #
# --------------------------------------------------------------------------- #
def _rate(flags: list[bool]) -> float:
    return sum(flags) / len(flags) if flags else math.nan


def sweep(in_scope: list[float], oos: list[float], thresholds: list[float]) -> list[dict]:
    """Abstain when score < threshold. One row of metrics per threshold."""
    rows = []
    for tau in thresholds:
        far = _rate([s < tau for s in in_scope])
        oos_acc = _rate([s < tau for s in oos])
        rows.append(
            {
                "threshold": tau,
                "oos_abstention_acc": oos_acc,
                "in_scope_false_abstention_rate": far,
                "balanced_accuracy": ((1 - far) + oos_acc) / 2,
            }
        )
    return rows


POLICIES = ("zero-far", "max-balanced")
DEFAULT_POLICY = "zero-far"


def _middle_of(tied: list[dict]) -> dict:
    tied = sorted(tied, key=lambda r: r["threshold"])
    return {**tied[(len(tied) - 1) // 2], "tied_range": (tied[0]["threshold"], tied[-1]["threshold"])}


def _valid(rows: list[dict]) -> list[dict]:
    valid = [r for r in rows if not math.isnan(r["balanced_accuracy"])]
    if not valid:
        raise ValueError("no valid sweep rows (need in-scope and out-of-scope scores)")
    return valid


def select_threshold(rows: list[dict], policy: str = DEFAULT_POLICY) -> dict:
    """Select a threshold from a sweep according to ``policy`` (see module docstring)."""
    valid = _valid(rows)
    if policy == "zero-far":
        lowest_far = min(r["in_scope_false_abstention_rate"] for r in valid)
        tied = [r for r in valid if math.isclose(r["in_scope_false_abstention_rate"], lowest_far, abs_tol=1e-9)]
        best_oos = max(r["oos_abstention_acc"] for r in tied)
        tied = [r for r in tied if math.isclose(r["oos_abstention_acc"], best_oos, abs_tol=1e-9)]
        return _middle_of(tied)
    if policy != "max-balanced":
        raise ValueError(f"unknown policy {policy!r}; expected one of {POLICIES}")
    best = max(r["balanced_accuracy"] for r in valid)
    tied = [r for r in valid if math.isclose(r["balanced_accuracy"], best, abs_tol=1e-9)]
    lowest_far = min(r["in_scope_false_abstention_rate"] for r in tied)
    return _middle_of([r for r in tied if math.isclose(r["in_scope_false_abstention_rate"], lowest_far, abs_tol=1e-9)])


def leave_one_out(
    in_scope: list[float], oos: list[float], thresholds: list[float], policy: str = DEFAULT_POLICY
) -> dict:
    """Re-select the threshold without each sample and predict that sample."""
    samples = [(s, False) for s in in_scope] + [(s, True) for s in oos]
    predictions, taus = [], []
    for i, (score, should_abstain) in enumerate(samples):
        rest_in = [s for j, (s, o) in enumerate(samples) if j != i and not o]
        rest_oos = [s for j, (s, o) in enumerate(samples) if j != i and o]
        if not rest_in or not rest_oos:
            continue
        tau = select_threshold(sweep(rest_in, rest_oos, thresholds), policy)["threshold"]
        taus.append(tau)
        predictions.append((should_abstain, score < tau))
    oos_acc = _rate([pred for should, pred in predictions if should])
    far = _rate([pred for should, pred in predictions if not should])
    return {
        "n_folds": len(predictions),
        "loo_oos_abstention_acc": oos_acc,
        "loo_false_abstention_rate": far,
        "loo_balanced_accuracy": ((1 - far) + oos_acc) / 2,
        "tau_mean": statistics.fmean(taus) if taus else math.nan,
        "tau_min": min(taus) if taus else math.nan,
        "tau_max": max(taus) if taus else math.nan,
    }


def calibrate(
    rows: list[dict], regime: str, score_field: str, grid: list[float], policy: str = DEFAULT_POLICY
) -> dict | None:
    """Layer 1: optimise on in-scope vs. off-domain OOS; Layer 2: diagnose in-domain OOS."""
    subset = [r for r in rows if r["regime"] == regime and r[score_field] is not None]
    in_scope = [r[score_field] for r in subset if r["in_scope"]]
    oos = [r[score_field] for r in subset if not r["in_scope"] and r.get("oos_type", OFF_DOMAIN) == OFF_DOMAIN]
    in_domain = [r for r in subset if not r["in_scope"] and r.get("oos_type") == IN_DOMAIN]
    if not in_scope or not oos:
        return None
    table = sweep(in_scope, oos, grid)
    selected = select_threshold(table, policy)
    tau = selected["threshold"]
    return {
        "regime": regime,
        "score": score_field,
        "policy": policy,
        "n_in_scope": len(in_scope),
        "n_oos": len(oos),
        "max_oos_score": max(oos),
        "min_in_scope_score": min(in_scope),
        "selected": selected,
        "loo": leave_one_out(in_scope, oos, grid, policy),
        "sweep": table,
        "in_domain": {
            "n": len(in_domain),
            "blocked_rate": _rate([r[score_field] < tau for r in in_domain]),
            "scores": {r["id"]: r[score_field] for r in in_domain},
        },
    }


# --------------------------------------------------------------------------- #
# Score collection (retrieval + reranking, no generation)                     #
# --------------------------------------------------------------------------- #
def collect_scores(questions, pdfs, client, prefixes: bool, args) -> list[dict]:
    import run_experiments as rx  # same collections/naming as the evaluation runner

    variant = replace(rx.BASELINE, use_task_prefixes=prefixes)
    collection, embedder = rx.collection_for(client, pdfs, variant, args, {})
    pipeline = RAGPipeline(collection, reranker_model=reranker.get_cross_encoder(), embedder=embedder)
    settings = RetrievalSettings(cross_lingual_mode="off", abstain_below_threshold=False)
    rows = []
    for q in questions:
        p = pipeline.prepare(q["question"], settings)
        cross = p.docs_language is not None and p.query_language != p.docs_language
        top = p.rerank.scored[0] if p.rerank and p.rerank.scored else None
        rows.append(
            {
                "id": q["id"],
                "category": q["category"],
                "language": q.get("language"),
                "prefixes": prefixes,
                "query_language": p.query_language,
                "docs_language": p.docs_language,
                "cross_lingual": cross,
                "regime": "B" if cross else "A",
                "in_scope": not is_out_of_scope(q),
                "oos_type": oos_type(q),
                "best_score": top.score if top else None,
                "best_logit": top.logit if top else None,
                "best_cosine": p.best_cosine,
                "top_chunk": p.retrieved[0].id if p.retrieved else None,
            }
        )
        print(
            f"   {q['id']:>4} {q['category'][:14]:14} {p.query_language}->{p.docs_language} "
            f"CE={rows[-1]['best_score'] if top is None else round(top.score, 3)}  cos={round(p.best_cosine or 0, 3)}"
        )
    return rows


# --------------------------------------------------------------------------- #
# Report                                                                      #
# --------------------------------------------------------------------------- #
def pct(x: float) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f}%"


def num(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def report(results: dict, rows: list[dict], dataset: Path, policy: str = DEFAULT_POLICY) -> str:
    lines = [
        f"# Threshold calibration — {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"Dataset: `{dataset}` · retrieval only (no LLM) · baseline chunking 1500/100, top-k 10, rerank 3.",
        f"Selection policy: **{policy}** (see `eval/calibrate_thresholds.py`).",
        "Abstain when score < threshold. Balanced accuracy = ((1 − false abstention) + OOS accuracy) / 2.",
        "",
        "## Recommended thresholds",
        "",
        "Layer 1 — optimised on in-scope vs. **off-domain** Out-of-Scope questions:",
        "",
        "| Prefixes | Regime | Score | n in-scope / OOS | Selected τ | Tied range | OOS acc. | False abst. "
        "| Bal. acc. | LOO bal. acc. | LOO τ (mean, range) | max OOS score | min in-scope score |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (prefixes, regime), res in results.items():
        if res is None:
            lines.append(f"| {prefixes} | {regime} | — | not enough questions in this regime | | | | | | | | | |")
            continue
        s, loo = res["selected"], res["loo"]
        lines.append(
            f"| {prefixes} | {regime} | {res['score']} | {res['n_in_scope']} / {res['n_oos']} | "
            f"**{s['threshold']:.2f}** | {s['tied_range'][0]:.2f}–{s['tied_range'][1]:.2f} | "
            f"{pct(s['oos_abstention_acc'])} | {pct(s['in_scope_false_abstention_rate'])} | "
            f"{num(s['balanced_accuracy'])} | {num(loo['loo_balanced_accuracy'])} | "
            f"{num(loo['tau_mean'])} ({num(loo['tau_min'])}–{num(loo['tau_max'])}) | "
            f"{num(res['max_oos_score'])} | {num(res['min_in_scope_score'])} |"
        )
    lines += [
        "",
        "Regime A = monolingual (τ_CE on the cross-encoder sigmoid score). "
        "Regime B = cross-lingual (τ_cos on the best cosine similarity, `cosine_fallback`).",
        "",
        "## Layer 2 — in-domain Out-of-Scope (diagnostic, not optimised)",
        "",
        "On-topic but unanswerable questions: a relevance gate is not expected to block them; the system prompt must.",
        "",
        "| Prefixes | Regime | Score | n | Blocked at selected τ | Individual scores |",
        "|---|---|---|---|---|---|",
    ]
    for (prefixes, regime), res in results.items():
        if res is None or not res["in_domain"]["n"]:
            continue
        diag = res["in_domain"]
        scores = ", ".join(f"{k} {num(v)}" for k, v in diag["scores"].items())
        lines.append(
            f"| {prefixes} | {regime} | {res['score']} | {diag['n']} | {pct(diag['blocked_rate'])} | {scores} |"
        )
    lines += ["", "## All questions", "",
              "| Prefixes | ID | Category | OOS type | Lang | Regime | CE score | Cosine | Top chunk |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['prefixes']} | {r['id']} | {r['category']} | {r.get('oos_type') or '—'} | "
            f"{r['query_language']}→{r['docs_language']} | {r['regime']} | {num(r['best_score'])} | "
            f"{num(r['best_cosine'])} | `{r['top_chunk']}` |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, help="calibration set JSON (required unless --scores-csv)")
    parser.add_argument("--pdf-dir", type=Path, help="corpus folder (required unless --scores-csv)")
    parser.add_argument("--scores-csv", type=Path, help="recompute from a saved calibration_<ts>.csv (no Ollama)")
    parser.add_argument("--policy", choices=POLICIES, default=DEFAULT_POLICY)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_RESULTS_DIR / "chroma-eval")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--prefixes", choices=["both", "off", "on"], default="both")
    parser.add_argument("--no-preserve-ids", action="store_true")
    parser.add_argument("--doc-type", default=config.DEFAULT_DOC_TYPE)
    parser.add_argument("--language", default=config.DEFAULT_LANGUAGE)
    parser.add_argument("--doc-version", default=config.DEFAULT_VERSION)
    return parser.parse_args()


def load_scores_csv(path: Path) -> list[dict]:
    """Rows saved by a previous run (types restored)."""
    def number(value: str):
        return None if value in ("", "None") else float(value)

    rows = []
    with path.open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(
                {
                    **r,
                    "prefixes": r["prefixes"] == "True",
                    "cross_lingual": r["cross_lingual"] == "True",
                    "in_scope": r["in_scope"] == "True",
                    "oos_type": r.get("oos_type") or None,
                    "best_score": number(r["best_score"]),
                    "best_logit": number(r.get("best_logit", "")),
                    "best_cosine": number(r["best_cosine"]),
                }
            )
    return rows


def calibrate_all(rows: list[dict], policy: str) -> dict:
    results = {}
    for prefixes in sorted({r["prefixes"] for r in rows}):
        scores = [r for r in rows if r["prefixes"] == prefixes]
        results[(prefixes, "A")] = calibrate(scores, "A", "best_score", CE_GRID, policy)
        results[(prefixes, "B")] = calibrate(scores, "B", "best_cosine", COS_GRID, policy)
    return results


def main() -> int:
    from src import vectorstore

    args = parse_args()
    if args.scores_csv:
        rows = load_scores_csv(args.scores_csv)
        source = args.scores_csv
    else:
        if not (args.dataset and args.pdf_dir):
            print("--dataset and --pdf-dir are required (or use --scores-csv).", file=sys.stderr)
            return 2
        questions = load_questions(args.dataset)
        pdfs = sorted(p for p in args.pdf_dir.iterdir() if p.suffix.lower() == ".pdf") if args.pdf_dir.is_dir() else []
        if not pdfs:
            print(f"No PDFs found in {args.pdf_dir}", file=sys.stderr)
            return 2
        status = ollama_manager.ensure_ollama_running()
        if not status.has_model(config.EMBEDDING_MODEL):
            print(f"Ollama/embedding model not available ({config.EMBEDDING_MODEL}).", file=sys.stderr)
            return 3
        client = vectorstore.get_client(args.db_path)
        settings = {"both": (False, True), "off": (False,), "on": (True,)}[args.prefixes]
        rows = []
        for prefixes in settings:
            print(f"\n== Collecting scores (task prefixes: {prefixes})")
            rows += collect_scores(questions, pdfs, client, prefixes, args)
        source = args.dataset

    results = calibrate_all(rows, args.policy)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / f"calibration_{stamp}"
    if not args.scores_csv:
        with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with open(f"{base}_sweep.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["prefixes", "regime", "score", "threshold", "oos_abstention_acc",
                            "in_scope_false_abstention_rate", "balanced_accuracy"]
        )
        writer.writeheader()
        for (prefixes, regime), res in results.items():
            for r in (res or {}).get("sweep", []):
                writer.writerow({"prefixes": prefixes, "regime": regime, "score": res["score"], **r})
    text = report(results, rows, source, args.policy)
    base.with_suffix(".md").write_text(text, encoding="utf-8")
    print("\n" + text.split("## All questions")[0])
    print(f"Written: {base}.md{'' if args.scores_csv else f', {base}.csv'}, {base}_sweep.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
