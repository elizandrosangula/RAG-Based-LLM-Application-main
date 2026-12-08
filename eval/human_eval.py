"""Blind human verification of the RAGAS judge (Chapter 6, threats to validity).

Sub-commands:

    prepare    Stratified, reproducible sample of a run's answers (default: the E1
               baseline, 2 questions per category, seed 42) written as a BLIND sheet
               — question, answer, the labelled passages the generator saw and the
               ground truth, without the judge's scores — plus a separate
               ``judge_key.csv`` with the judge's scores.
    agreement  After the sheet is filled in: Spearman correlation (with p-value),
               mean absolute error and mean bias (human − judge) per metric.
    prepare-retrieval / agreement-retrieval
               The same for the retrieval metrics (context recall, context
               precision): question, reference answer and the passages, WITHOUT the
               system answer. ``--sample same`` uses the in-scope questions of the
               frozen 12-question sample (``judge_key.csv``); ``--sample disjoint``
               draws 2 other in-scope questions per category (seed 42), for an
               evaluator who has already seen the judge's scores of the 12.
               Human context precision is the rank-weighted average precision of
               the per-passage relevance marks, as in RAGAS.

Sampling: for each in-scope category, one answered question and one refused
(or, if none was refused, a second answered one); for Out-of-Scope, one
off-domain and one in-domain question. Outputs go to
``<run>/human_eval/`` (ignored by git: they contain document excerpts).

Rubric (scale 0 / 0.5 / 1):
  Faithfulness  1   every factual claim is supported by the passages (or a correct
                    abstention on an out-of-scope question, inventing nothing)
                0.5 the core answer is supported, but a minor detail is not, or a
                    page is cited wrongly
                0   material hallucination / contradiction with the passages
  Relevancy     1   answers the question directly and completely (or abstains
                    correctly on an out-of-scope question)
                0.5 partial answer
                0   wrong refusal of an in-scope question, or off-topic answer

Examples:
    python eval/human_eval.py prepare --run-dir eval/results/final-v1
    python eval/human_eval.py agreement --run-dir eval/results/final-v1
    python eval/human_eval.py prepare-retrieval --run-dir eval/results/final-v1 --sample same
    python eval/human_eval.py agreement-retrieval --run-dir eval/results/final-v1 --sample same
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from src import config  # noqa: E402

BASELINE_KEY = "cs1500_ov100_k10_r3_rerank"
IN_SCOPE_CATEGORIES = ["Factual Lookup", "Requirement Queries", "Process/Workflow", "Cross-Document", "Bilingual"]
OOS_OFF_DOMAIN = ["Q38", "Q39"]  # European Commission president, weather
OOS_IN_DOMAIN = ["Q37", "Q40"]   # INPI share price, Oracle admin credentials
METRIC_PAIRS = {"faithfulness": ("human_faithfulness", "judge_faithfulness"),
                "relevancy": ("human_relevancy", "judge_answer_relevancy")}
SHEET_COLUMNS = ["id", "category", "language", "question", "ground_truth", "answer", "passages",
                 "human_faithfulness", "human_relevancy", "notes"]
RUBRIC = """\
**Escala 0 / 0.5 / 1** — preencher as colunas `human_faithfulness` e `human_relevancy` em `sheet_blind.csv`
(aceita `0,5` ou `0.5`). Avaliar só com base nas passagens mostradas (o que o sistema viu) e na resposta de referência.

| Nota | Faithfulness (fidelidade às passagens) | Relevância / utilidade |
|---|---|---|
| **1** | Todas as afirmações factuais estão suportadas pelas passagens (ou abstenção correta numa pergunta fora do âmbito, sem inventar factos) | Responde direta e completamente (ou abstém-se corretamente fora do âmbito) |
| **0.5** | A resposta central está suportada, mas um detalhe menor não está, ou há um erro de citação de página | Resposta parcial |
| **0** | Alucinação material / contradição com as passagens | Recusa indevida de uma pergunta dentro do âmbito, ou resposta fora do tema |
"""
RETRIEVAL_PAIRS = {"context_recall": ("human_context_recall", "judge_context_recall"),
                   "context_precision": ("human_context_precision", "judge_context_precision")}
RETRIEVAL_RUBRIC = """\
Avaliação **só da recuperação**: a resposta do sistema não é mostrada de propósito. Para cada pergunta compara a
**resposta de referência** com as **passagens recuperadas** (pela ordem em que o sistema as recebeu).

| Coluna | Valores | Critério |
|---|---|---|
| `human_context_recall` | **0 / 0.5 / 1** | **1** = toda a informação da resposta de referência está presente nas passagens · **0.5** = só parte · **0** = nenhuma |
| `relevant_1`, `relevant_2`, … | **0 / 1** | **1** = a passagem contém informação útil para obter a resposta de referência · **0** = não contém |

A *context precision* humana é calculada pelo script a partir das marcas `relevant_k` (precisão média ponderada pela
posição, a mesma fórmula do RAGAS), pelo que passagens relevantes nas primeiras posições valem mais.
Aceita `0,5` ou `0.5`.
"""


# --------------------------------------------------------------------------- #
# Sampling (pure, unit tested)                                                #
# --------------------------------------------------------------------------- #
def stratified_sample(
    records: list[dict],
    is_refusal,
    seed: int = 42,
    oos_off: list[str] = OOS_OFF_DOMAIN,
    oos_in: list[str] = OOS_IN_DOMAIN,
) -> list[str]:
    """Question ids: per in-scope category one answered + one refused (or a 2nd answered),
    plus one off-domain and one in-domain Out-of-Scope question. Deterministic for a seed."""
    rng = random.Random(seed)
    by_id = {r["id"]: r for r in records}
    chosen: list[str] = []
    for category in IN_SCOPE_CATEGORIES:
        ids = sorted(r["id"] for r in records if r["category"] == category)
        answered = [i for i in ids if not is_refusal(by_id[i])]
        refused = [i for i in ids if is_refusal(by_id[i])]
        if answered:
            chosen.append(rng.choice(answered))
        pool = refused or [i for i in answered if i not in chosen]
        if pool:
            chosen.append(rng.choice(pool))
    for pool in (oos_off, oos_in):
        available = [i for i in pool if i in by_id]
        if available:
            chosen.append(rng.choice(available))
    return chosen


def retrieval_sample(records: list[dict], frozen_ids: list[str], sample: str, seed: int = 42,
                     per_category: int = 2) -> list[str]:
    """In-scope ids for the retrieval sheet: ``same`` keeps the in-scope questions of the
    frozen sample (in its order); ``disjoint`` draws ``per_category`` other in-scope questions
    per category, never one of the frozen sample. Out-of-Scope questions have no reference
    passages, so context recall/precision are N/A for them."""
    by_id = {r["id"]: r for r in records}
    if sample == "same":
        return [i for i in frozen_ids if i in by_id and by_id[i]["category"] in IN_SCOPE_CATEGORIES]
    if sample != "disjoint":
        raise ValueError(f"unknown sample {sample!r}")
    rng = random.Random(seed)
    chosen: list[str] = []
    for category in IN_SCOPE_CATEGORIES:
        pool = sorted(r["id"] for r in records if r["category"] == category and r["id"] not in frozen_ids)
        chosen += sorted(rng.sample(pool, min(per_category, len(pool))))
    return chosen


def average_precision(relevant: list[float]) -> float:
    """Rank-weighted average precision of per-passage relevance marks (RAGAS
    LLMContextPrecisionWithReference): sum_k precision@k * rel_k / sum_k rel_k; 0 when no
    passage is relevant, NaN when a mark is missing."""
    if not relevant or any(math.isnan(v) for v in relevant):
        return math.nan
    hits, numerator = 0.0, 0.0
    for k, rel in enumerate(relevant, start=1):
        hits += rel
        numerator += (hits / k) * rel
    return numerator / hits if hits else 0.0


def _spearman_p(h: pd.Series, j: pd.Series) -> float:
    try:
        from scipy.stats import spearmanr
    except ImportError:  # optional: the report then omits p-values
        return math.nan
    return float(spearmanr(h, j).pvalue)


# --------------------------------------------------------------------------- #
# Agreement (pure, unit tested)                                               #
# --------------------------------------------------------------------------- #
def parse_score(value) -> float:
    """Human scores: accepts 0 / 0.5 / 1, with dot or comma; blank -> NaN."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    text = str(value).strip().replace(",", ".")
    if not text:
        return math.nan
    return float(text)


def agreement(sheet: pd.DataFrame, key: pd.DataFrame, pairs: dict = METRIC_PAIRS,
              derived: frozenset = frozenset()) -> dict:
    """Spearman ρ (and p-value), MAE and mean bias (human − judge) per metric, on rows scored
    by both. Columns in ``derived`` are computed by the script (not typed by the evaluator),
    so they are not checked against the 0/0.5/1 scale."""
    merged = sheet.merge(key, on="id", how="inner")
    results = {}
    for metric, (human_col, judge_col) in pairs.items():
        human = merged[human_col].map(parse_score)
        judge = pd.to_numeric(merged[judge_col], errors="coerce")
        mask = human.notna() & judge.notna()
        h, j = human[mask], judge[mask]
        invalid = [] if human_col in derived else sorted(set(h) - {0.0, 0.5, 1.0})
        diff = h - j
        computable = len(h) > 2 and h.nunique() > 1 and j.nunique() > 1
        rho = h.corr(j, method="spearman") if computable else math.nan
        p_value = _spearman_p(h, j) if computable else math.nan
        results[metric] = {
            "n": int(mask.sum()),
            "spearman": None if math.isnan(rho) else round(float(rho), 3),
            "spearman_p": None if math.isnan(p_value) else round(p_value, 3),
            "mae": round(float(diff.abs().mean()), 3) if len(h) else None,
            "mean_bias_human_minus_judge": round(float(diff.mean()), 3) if len(h) else None,
            "large_disagreements": sorted(merged.loc[mask][diff.abs() >= 0.5]["id"].tolist()),
            "invalid_human_values": invalid,
        }
    return results


# --------------------------------------------------------------------------- #
# Commands                                                                    #
# --------------------------------------------------------------------------- #
def load_evaluate_ragas():
    import importlib.util

    spec = importlib.util.spec_from_file_location("evaluate_ragas_for_human_eval", HERE / "evaluate_ragas.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prepare(args: argparse.Namespace) -> int:
    er = load_evaluate_ragas()
    run_dir: Path = args.run_dir
    payload = json.loads((run_dir / "variants" / f"{args.variant}.json").read_text(encoding="utf-8"))
    records = payload["records"]
    scores_path = run_dir / "ragas" / f"scores_{args.variant}.csv"
    if not scores_path.is_file():
        print(f"No judge scores at {scores_path}; run evaluate_ragas.py first.", file=sys.stderr)
        return 2
    scores = pd.read_csv(scores_path)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    names = {config.normalize_filename(c["file"]): c["file"] for c in manifest.get("corpus", [])}

    out_dir = args.out_dir or run_dir / "human_eval"
    if (out_dir / "sheet_blind.csv").is_file() and not args.force:
        # the sample depends on the refusal rules: once created (and possibly being filled
        # in), the sheet and its judge key are frozen
        print(f"{out_dir / 'sheet_blind.csv'} already exists (frozen sample); use --force to recreate it.",
              file=sys.stderr)
        return 2
    ids = stratified_sample(records, er.is_abstention, seed=args.seed)
    by_id = {r["id"]: r for r in records}
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, md = [], [
        f"# Verificação humana cega — run `{run_dir.name}`, variante `{args.variant}`",
        "",
        f"{len(ids)} perguntas (amostra estratificada, seed {args.seed}). Os scores do juiz automático **não** "
        "estão neste ficheiro (avaliação cega); estão em `judge_key.csv`, a abrir só depois de preencher.",
        "",
        RUBRIC,
    ]
    for n, qid in enumerate(ids, start=1):
        r = by_id[qid]
        passages = er.judge_contexts(r, names)
        rows.append({
            "id": qid, "category": r["category"], "language": r.get("language"), "question": r["question"],
            "ground_truth": r["ground_truth"], "answer": r["answer"], "passages": "\n\n---\n\n".join(passages),
            "human_faithfulness": "", "human_relevancy": "", "notes": "",
        })
        md += [
            f"## {n}. {qid} — {r['category']} ({r.get('language')})",
            "",
            f"**Pergunta:** {r['question']}",
            "",
            f"**Resposta de referência:** {r['ground_truth']}",
            "",
            "**Resposta do sistema:**",
            "",
            "> " + r["answer"].strip().replace("\n", "\n> "),
            "",
            "<details><summary>Passagens que o sistema viu</summary>",
            "",
            *([f"```\n{p}\n```" for p in passages] or ["_(nenhuma)_"]),
            "",
            "</details>",
            "",
            "human_faithfulness: ____ · human_relevancy: ____ · notas: ____",
            "",
        ]
    pd.DataFrame(rows, columns=SHEET_COLUMNS).to_csv(out_dir / "sheet_blind.csv", sep=";", index=False, encoding="utf-8-sig")
    (out_dir / "sheet_blind.md").write_text("\n".join(md), encoding="utf-8")

    key = scores.set_index("id").loc[ids].reset_index()
    pd.DataFrame({
        "id": key["id"],
        "judge_faithfulness": key["faithfulness"],
        "judge_answer_relevancy": key["answer_relevancy"],
        "judge_context_recall": key.get("context_recall"),
        "judge_context_precision": key.get("context_precision"),
        "judge_model": (manifest.get("ragas") or {}).get("judge_model", args.judge_label),
    }).to_csv(out_dir / "judge_key.csv", index=False, encoding="utf-8")
    print(f"Sample: {', '.join(ids)}")
    print(f"Fill in:  {out_dir / 'sheet_blind.csv'}   (read: {out_dir / 'sheet_blind.md'})")
    print(f"Key:      {out_dir / 'judge_key.csv'}   (do not open before scoring)")
    return 0


def _fmt(value) -> str:
    return "—" if value is None else str(value)


def write_agreement(results: dict, out_dir: Path, stem: str, title: str) -> str:
    lines = [f"# {title}", "",
             "| Métrica | n | Spearman ρ | p | MAE | Viés (humano − juiz) | Discordâncias ≥ 0.5 |",
             "|---|---|---|---|---|---|---|"]
    for metric, r in results.items():
        lines.append(
            f"| {metric} | {r['n']} | {_fmt(r['spearman'])} | {_fmt(r['spearman_p'])} | {_fmt(r['mae'])} | "
            f"{_fmt(r['mean_bias_human_minus_judge'])} | {', '.join(r['large_disagreements']) or '—'} |"
        )
        if r["invalid_human_values"]:
            lines.append(f"\n⚠️ {metric}: valores fora da escala 0/0.5/1: {r['invalid_human_values']}")
    text = "\n".join(lines) + "\n"
    (out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    (out_dir / f"{stem}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return text


def report(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or args.run_dir / "human_eval"
    sheet = pd.read_csv(out_dir / "sheet_blind.csv", sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    key = pd.read_csv(out_dir / "judge_key.csv")
    print(write_agreement(agreement(sheet, key), out_dir, "agreement", "Concordância humano × juiz"))
    return 0


def _retrieval_suffix(sample: str) -> str:
    return "" if sample == "same" else f"_{sample}"


def prepare_retrieval(args: argparse.Namespace) -> int:
    er = load_evaluate_ragas()
    run_dir: Path = args.run_dir
    out_dir = args.out_dir or run_dir / "human_eval"
    suffix = _retrieval_suffix(args.sample)
    sheet_path = out_dir / f"sheet_blind_retrieval{suffix}.csv"
    if sheet_path.is_file() and not args.force:
        print(f"{sheet_path} already exists; use --force to recreate it.", file=sys.stderr)
        return 2
    frozen_key = out_dir / "judge_key.csv"
    if not frozen_key.is_file():
        print(f"No frozen sample at {frozen_key}; run 'prepare' first.", file=sys.stderr)
        return 2
    frozen_ids = pd.read_csv(frozen_key)["id"].tolist()
    records = json.loads((run_dir / "variants" / f"{args.variant}.json").read_text(encoding="utf-8"))["records"]
    scores = pd.read_csv(run_dir / "ragas" / f"scores_{args.variant}.csv")
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    names = {config.normalize_filename(c["file"]): c["file"] for c in manifest.get("corpus", [])}

    ids = retrieval_sample(records, frozen_ids, args.sample, seed=args.seed)
    by_id = {r["id"]: r for r in records}
    passages = {qid: er.judge_contexts(by_id[qid], names) for qid in ids}
    k_max = max((len(p) for p in passages.values()), default=0)
    columns = (["id", "category", "language", "question", "ground_truth"]
               + [f"passage_{k}" for k in range(1, k_max + 1)] + ["human_context_recall"]
               + [f"relevant_{k}" for k in range(1, k_max + 1)] + ["notes"])
    sample_note = ("as perguntas dentro do âmbito da amostra congelada de `judge_key.csv`" if args.sample == "same"
                   else f"perguntas dentro do âmbito **fora** da amostra de `judge_key.csv` (seed {args.seed})")
    rows, md = [], [
        f"# Verificação cega da recuperação — run `{run_dir.name}`, variante `{args.variant}`",
        "",
        f"{len(ids)} perguntas: {sample_note}. Os scores do juiz estão em `judge_key_retrieval{suffix}.csv`, "
        "a abrir só depois de preencher.",
        "",
        RETRIEVAL_RUBRIC,
    ]
    for n, qid in enumerate(ids, start=1):
        r, ps = by_id[qid], passages[qid]
        row = {"id": qid, "category": r["category"], "language": r.get("language"), "question": r["question"],
               "ground_truth": r["ground_truth"], "human_context_recall": "", "notes": ""}
        for k in range(1, k_max + 1):
            row[f"passage_{k}"] = ps[k - 1] if k <= len(ps) else ""
            row[f"relevant_{k}"] = "" if k <= len(ps) else "n/a"
        rows.append(row)
        md += [
            f"## {n}. {qid} — {r['category']} ({r.get('language')})",
            "",
            f"**Pergunta:** {r['question']}",
            "",
            f"**Resposta de referência:** {r['ground_truth']}",
            "",
            *[f"**Passagem {k}:**\n\n```\n{p}\n```\n" for k, p in enumerate(ps, start=1)],
            "human_context_recall: ____ · " + " · ".join(f"relevant_{k}: __" for k in range(1, len(ps) + 1)),
            "",
        ]
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(sheet_path, sep=";", index=False, encoding="utf-8-sig")
    (out_dir / f"sheet_blind_retrieval{suffix}.md").write_text("\n".join(md), encoding="utf-8")
    key = scores.set_index("id").loc[ids].reset_index()
    pd.DataFrame({
        "id": key["id"],
        "judge_context_recall": key["context_recall"],
        "judge_context_precision": key["context_precision"],
        "judge_model": (manifest.get("ragas") or {}).get("judge_model", args.judge_label),
    }).to_csv(out_dir / f"judge_key_retrieval{suffix}.csv", index=False, encoding="utf-8")
    print(f"Sample ({args.sample}): {', '.join(ids)}")
    print(f"Fill in:  {sheet_path}   (read: {out_dir / f'sheet_blind_retrieval{suffix}.md'})")
    print(f"Key:      {out_dir / f'judge_key_retrieval{suffix}.csv'}   (do not open before scoring)")
    return 0


def human_context_precision(sheet: pd.DataFrame) -> pd.Series:
    """Average precision per row from the ``relevant_k`` marks ("n/a" = no k-th passage)."""
    cols = sorted((c for c in sheet.columns if c.startswith("relevant_")), key=lambda c: int(c.split("_")[1]))

    def mark(text: str) -> float:
        try:
            value = parse_score(text) if text not in ("", "nan") else math.nan
        except ValueError:
            return math.nan
        return value if value in (0.0, 1.0) else math.nan  # relevance is binary

    def row_ap(row) -> float:
        marks = [str(row[c]).strip().lower() for c in cols]
        return average_precision([mark(m) for m in marks if m not in ("n/a", "na")])

    return sheet.apply(row_ap, axis=1)


def report_retrieval(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or args.run_dir / "human_eval"
    suffix = _retrieval_suffix(args.sample)
    sheet = pd.read_csv(out_dir / f"sheet_blind_retrieval{suffix}.csv", sep=None, engine="python",
                        encoding="utf-8-sig", dtype=str)
    invalid_marks = sorted({
        v for c in sheet.columns if c.startswith("relevant_")
        for v in sheet[c].dropna().map(lambda s: s.strip().lower())
        if v not in ("0", "1", "n/a", "na", "")
    })
    sheet["human_context_precision"] = human_context_precision(sheet)
    key = pd.read_csv(out_dir / f"judge_key_retrieval{suffix}.csv")
    results = agreement(sheet, key, RETRIEVAL_PAIRS, derived=frozenset({"human_context_precision"}))
    if invalid_marks:
        results["context_precision"]["invalid_human_values"] = invalid_marks
    print(write_agreement(results, out_dir, f"retrieval_agreement{suffix}",
                          f"Concordância humano × juiz — recuperação ({args.sample})"))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="create the blind sheet and the judge key")
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--variant", default=BASELINE_KEY)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--judge-label", default="qwen2.5:3b", help="judge name recorded in judge_key.csv")
    p.add_argument("--force", action="store_true", help="recreate an existing (frozen) sheet")
    a = sub.add_parser("agreement", help="human-judge agreement after filling in the sheet")
    a.add_argument("--run-dir", required=True, type=Path)
    a.add_argument("--out-dir", type=Path)
    pr = sub.add_parser("prepare-retrieval", help="blind sheet for context recall / context precision")
    pr.add_argument("--run-dir", required=True, type=Path)
    pr.add_argument("--variant", default=BASELINE_KEY)
    pr.add_argument("--sample", choices=["same", "disjoint"], default="same")
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--out-dir", type=Path)
    pr.add_argument("--judge-label", default="qwen2.5:3b")
    pr.add_argument("--force", action="store_true")
    ar = sub.add_parser("agreement-retrieval", help="agreement for the retrieval sheet")
    ar.add_argument("--run-dir", required=True, type=Path)
    ar.add_argument("--sample", choices=["same", "disjoint"], default="same")
    ar.add_argument("--out-dir", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    commands = {"prepare": prepare, "agreement": report,
                "prepare-retrieval": prepare_retrieval, "agreement-retrieval": report_retrieval}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
