"""Compute the four RAGAS metrics (Chapter 6) for a run of ``run_experiments.py``.

Metrics: faithfulness, answer_relevancy, context_recall, context_precision.
Hallucination rate is reported as ``1 - faithfulness`` (definition of Section 6.1).

Everything runs locally through Ollama: by default the judge is the same
``llama3.2:3b`` and the embeddings are ``nomic-embed-text``. Because judging
with the generator itself may bias the scores (threat to validity, Section
6.3.5), ``--judge-model`` lets you use another *local* model. Recommended:
``qwen2.5:3b`` (``ollama pull qwen2.5:3b``, ~1.9 GB, fits in little RAM;
independent of the LLaMA family and reliable at the JSON verdicts RAGAS needs,
whereas ``llama3.2:3b`` often fails and leaves metrics empty). Fallback:
``qwen2.5:7b``. Use ``--num-ctx 4096`` (6144–8192 only for E4 without reranking).

Judging is checkpointed every ``--checkpoint-every`` questions (default 5) in
``<out>/partial_<variant>.csv``: after a crash or power cut, running the same
command again judges only the missing questions (RAGAS scores each question
independently, so the scores are the same as in a single pass).

Smoke test before a full run (does not overwrite the final results):
    python eval/evaluate_ragas.py --run-dir <run> --variants <key> --limit 5 --out-name ragas-smoke

Notes
-----
- Standalone-LLM answers (E5) are judged against the contexts retrieved by the
  baseline RAG for the same question; only faithfulness and answer relevancy
  are computed for them (as in Table 6.8).
- For Out-of-Scope questions the retrieval metrics are not meaningful and are
  reported as empty (N/A), as in Appendix B.
- Abstention metrics (no LLM judge needed):
    abstention_accuracy_oos         share of Out-of-Scope questions answered with an
                                    abstention (pipeline abstention or explicit refusal)
    false_abstention_rate_in_scope  share of in-scope questions wrongly refused

Requires: pip install -r requirements-eval.txt

Example:
    python eval/evaluate_ragas.py --run-dir eval/results/20261205-101500
    python eval/evaluate_ragas.py --run-dir eval/results/20261205-101500 --judge-model qwen2.5:7b --variants standalone_llm
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage analytics sent by ragas
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from src import config, ollama_manager  # noqa: E402

METRICS = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]
RETRIEVAL_METRICS = ["context_recall", "context_precision"]
RENAME = {"llm_context_precision_with_reference": "context_precision", "response_relevancy": "answer_relevancy"}
OUT_OF_SCOPE = "Out-of-Scope"
ABSTENTION_METRICS = ["abstention_accuracy_oos", "false_abstention_rate_in_scope"]

# Explicit refusals written by the LLM (heuristic, PT + EN). Generic verbs
# ("does not specify", "não menciona") only count when their subject is the
# context/documents: "O requisito não especifica prazo [1]" is a valid answer.
# "fora do âmbito" alone is not used: it occurs literally in the Caderno de
# Encargos ("fora do âmbito do SISTEMA", p. 19; "FORA DO ÂMBITO", p. 26).
_PT_SOURCE = r"(o contexto|os documentos|o documento|as passagens|a passagem|a documentação|o texto)( fornecid[oa]s?)?"
_EN_SOURCE = r"(the )?(provided |given )?(context|documents?|passages?|documentation|text)"
REFUSAL_PATTERN = re.compile(
    "|".join(
        [
            # Portuguese
            r"não (encontrei|consegui encontrar|tenho (acesso|informaç|dados))",
            r"não (posso|consigo) responder|não é possível responder",
            r"não (contêm|contém|contem) (esta|essa|a|qualquer|suficiente|informaç)",
            rf"{_PT_SOURCE} não (fornecem?|mencionam?|especificam?|incluem?|dispõem?|referem?)",
            r"não consta(m)? (d[oa]s?|n[oa]s?) (contexto|documentos?|passagens|documentação)",
            r"não (há|existe) (nenhuma |qualquer )?(informaç|dados suficientes)|informação não (está|consta)",
            # answer opening with the source as subject: "O passageo [6] Document: x.pdf | Page: 36 não
            # menciona explicitamente ..." (not "O sistema ... não especifica explicitamente", a partial answer)
            r"^(o|a|os|as) (texto|passage\w*|passage[mn]s?|documentos?|contexto)\b[^\n]{0,80}?"
            r"não (menciona|refere|especifica|indica)m? explicitamente",
            r"sem informação suficiente|informação insuficiente|não há dados suficientes",
            r"fora do âmbito d(a|o|os|as) (document|context|conhecimento|passagens)",
            # passive voice: "não é mencionado (explicitamente) nos documentos fornecidos"
            r"não (é|está|são|estão|foi|foram) (explicitamente )?(mencionad|especificad|referid|indicad|descrit|definid)"
            r"[oa]s? (explicitamente )?(n[oa]s?|em) (documentos?|contexto|passagens|documentação)",
            # "não há (nenhuma) previsão meteorológica mencionada nos documentos fornecidos"
            r"não (há|existe) [^.\n]{0,80}(mencionad|referid|indicad|descrit)[oa]s? (n[oa]s?|em) "
            r"(documentos?|contexto|passagens|documentação)",
            # English
            rf"{_EN_SOURCE} do(es)? not (contain|provide|mention|include|specify)",
            rf"none of the (provided |given )?(context|documents?|passages?|sources?|texts?) "
            r"(contains?|provides?|mentions?|includes?|specif(y|ies))",
            r"not (available|mentioned|provided|stated|found) in the (provided |given )?(context|documents?)",
            r"insufficient information|not enough information|cannot be determined",
            r"could not find|(cannot|can't|unable to) answer",
            r"no (relevant |specific )?information (about|on|regarding|is)",
            r"outside the scope of (the |these |our )?(provided |given |internal )?(document|context)",
            r"I (don't|do not) (know|have (access|information|enough|real-time))",
            r"(is|are|was|were) not (explicitly )?(mentioned|specified|stated|described|defined|provided) "
            r"(explicitly )?in the (provided |given )?(context|documents?|passages?|documentation)",
            r"there (is|are) no [^.\n]{0,80}(mentioned|referenced|described|provided) in the (provided |given )?"
            r"(context|documents?|passages?|documentation)",
        ]
    ),
    re.IGNORECASE,
)
_CITATION = re.compile(r"\[\d+(,\s*p\.\s*\d+)?\]")
REFUSAL_HEAD_CHARS = 240   # a refusal must open the answer...
SHORT_ANSWER_CHARS = 350   # ...or the answer must be short and uncited


def is_abstention(record: dict) -> bool:
    """Pipeline abstention or an explicit refusal by the LLM.

    A refusal phrase only counts when it appears in the first 240 characters,
    or when the whole answer is short (< 350 chars) and cites no passage: a
    grounded answer that merely ends with a partial caveat is not an abstention.
    """
    if record.get("abstained"):
        return True
    answer = (record.get("answer") or "").strip()
    matches = list(REFUSAL_PATTERN.finditer(answer))
    if not matches:
        return False
    if any(m.start() < REFUSAL_HEAD_CHARS for m in matches):
        return True
    return len(answer) < SHORT_ANSWER_CHARS and not _CITATION.search(answer)


PAGE_CITATION = re.compile(r"(?:page|página|pagina|pág\.?|p\.)\s*:?\s*(\d{1,3})\b", re.IGNORECASE)


def citation_precision(record: dict) -> float:
    """Share of page numbers cited in the answer that the generator actually saw.

    Deterministic (no LLM judge): separates citation errors (e.g. "página 5" when
    the passage was page 31) from factual grounding. NaN when the answer cites no
    page or the record has no per-passage sources (E5 standalone).
    """
    seen = {int(src["page"]) for src in record.get("context_sources") or [] if str(src.get("page", "")).isdigit()}
    cited = {int(p) for p in PAGE_CITATION.findall(record.get("answer") or "")}
    if not seen or not cited:
        return math.nan
    return len(cited & seen) / len(cited)


def refresh_derived_columns(frame: pd.DataFrame, records: list[dict]) -> pd.DataFrame:
    """Recompute the judge-free columns (abstention, citation precision) from the records."""
    by_id = {r["id"]: r for r in records}
    frame["abstention"] = [is_abstention(by_id[i]) if i in by_id else a for i, a in zip(frame["id"], frame["abstention"])]
    frame["citation_precision"] = [citation_precision(by_id[i]) if i in by_id else math.nan for i in frame["id"]]
    return frame


def abstention_metrics(frame: pd.DataFrame) -> dict:
    """Abstention accuracy on Out-of-Scope and false abstentions on in-scope questions."""
    valid = frame[frame["error"].isna() | (frame["error"] == "")] if "error" in frame else frame
    oos = valid[valid["category"] == OUT_OF_SCOPE]["abstention"].astype(bool)
    in_scope = valid[valid["category"] != OUT_OF_SCOPE]["abstention"].astype(bool)
    return {
        "abstention_accuracy_oos": {"mean": round(oos.mean(), 3) if len(oos) else None, "n": int(len(oos))},
        "false_abstention_rate_in_scope": {
            "mean": round(in_scope.mean(), 3) if len(in_scope) else None,
            "n": int(len(in_scope)),
        },
    }


def recall_floor(frame: pd.DataFrame) -> dict:
    """Lower bound of context recall: in-scope questions the judge could not score count as 0.

    Judge failures are not missing at random (in the blind validation, the questions
    the judge left without a verdict had no relevant passage at all), so the mean over
    the valid cells alone is optimistic. None when the variant has no recall at all
    (standalone LLM).
    """
    in_scope = frame.loc[frame["category"] != OUT_OF_SCOPE, "context_recall"]
    if not in_scope.notna().any():
        return {"mean": None, "n": 0}
    return {"mean": round(in_scope.fillna(0).mean(), 3), "n": int(len(in_scope))}


def false_abstention_by_language(frame: pd.DataFrame, languages: dict[str, str]) -> dict[str, tuple[int, int]]:
    """{question language: (false abstentions, in-scope questions)} — e.g. EN questions on a PT corpus."""
    valid = frame[frame["error"].isna() | (frame["error"] == "")] if "error" in frame else frame
    in_scope = valid[valid["category"] != OUT_OF_SCOPE]
    langs = in_scope["id"].map(languages).fillna("?")
    return {
        lang: (int(group["abstention"].astype(bool).sum()), int(len(group)))
        for lang, group in in_scope.groupby(langs)
    }


def import_ragas():
    try:
        from ragas import EvaluationDataset, RunConfig, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except ImportError as exc:
        raise SystemExit(
            f"RAGAS is not installed ({exc}).\nInstall the evaluation extras: pip install -r requirements-eval.txt"
        ) from exc
    try:
        from langchain_ollama import ChatOllama, OllamaEmbeddings
    except ImportError:  # fallback: deprecated wrappers shipped with langchain-community
        from langchain_community.chat_models import ChatOllama
        from langchain_community.embeddings import OllamaEmbeddings
    return {
        "EvaluationDataset": EvaluationDataset,
        "RunConfig": RunConfig,
        "evaluate": evaluate,
        "LLMWrapper": LangchainLLMWrapper,
        "EmbWrapper": LangchainEmbeddingsWrapper,
        "metrics": {
            "faithfulness": Faithfulness,
            "answer_relevancy": ResponseRelevancy,
            "context_recall": LLMContextRecall,
            "context_precision": LLMContextPrecisionWithReference,
        },
        "ChatOllama": ChatOllama,
        "OllamaEmbeddings": OllamaEmbeddings,
    }


def judge_contexts(record: dict, display_names: dict[str, str]) -> list[str]:
    """The passages exactly as the generator saw them (``llm.format_context``).

    The generator cites "[n]", document names and pages, so the judge must see
    the same labels: with bare passages every citation ("According to input.pdf,
    page 31, ...") is judged unsupported and faithfulness collapses, while with
    labels a correct citation is grounded and a wrong page is rightly penalised.
    Records without per-passage sources (e.g. E5 standalone answers, judged against
    the baseline evidence) keep the bare passages.
    """
    contexts = record.get("contexts") or []
    sources = record.get("context_sources") or []
    if len(sources) != len(contexts):
        return contexts
    return [
        f"[{n}] Document: {display_names.get(src['source_file'], src['source_file'])} | Page: {src['page']}\n"
        f"{text.strip()}"
        for n, (src, text) in enumerate(zip(sources, contexts), start=1)
    ]


def evaluate_variant(
    records: list[dict], mode: str, ragas: dict, judge, embeddings, run_config, display_names: dict | None = None
) -> pd.DataFrame:
    """Return one row per question with the RAGAS scores (NaN when not computable)."""
    wanted = ["faithfulness", "answer_relevancy"] if mode == "standalone" else METRICS
    rows = [
        {
            "id": r["id"],
            "category": r["category"],
            "abstained": r.get("abstained"),
            "abstention": is_abstention(r),
            "citation_precision": citation_precision(r),
            "error": r.get("error"),
        }
        for r in records
    ]
    frame = pd.DataFrame(rows)
    for metric in METRICS:
        frame[metric] = math.nan

    usable = [i for i, r in enumerate(records) if not r.get("error") and r.get("answer") and r.get("contexts")]
    if usable:
        samples = [
            {
                "user_input": records[i]["question"],
                "response": records[i]["answer"],
                "retrieved_contexts": judge_contexts(records[i], display_names or {}),
                "reference": records[i]["ground_truth"],
            }
            for i in usable
        ]
        dataset = ragas["EvaluationDataset"].from_list(samples)
        metric_objs = [ragas["metrics"][name]() for name in wanted]
        result = ragas["evaluate"](
            dataset,
            metrics=metric_objs,
            llm=judge,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=True,
        )
        scores = result.to_pandas().rename(columns=RENAME)
        for metric in wanted:
            if metric in scores.columns:
                frame.loc[usable, metric] = scores[metric].to_numpy()

    oos = frame["category"] == OUT_OF_SCOPE
    frame.loc[oos, RETRIEVAL_METRICS] = math.nan
    frame["hallucination_rate"] = 1 - frame["faithfulness"]
    return frame


def _replace_atomically(path: Path, text: str) -> None:
    """Write via a temporary file so a crash mid-write never leaves a truncated checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def judge_in_batches(
    records: list[dict], evaluate, partial_csv: Path, batch_size: int
) -> tuple[pd.DataFrame, float]:
    """Judge ``records`` in batches, checkpointing every finished batch.

    After each batch the scores so far are saved to ``partial_csv`` (and the judge
    time to a ``.json`` beside it); a later invocation reloads them and judges only
    the questions still missing, so a crash (e.g. a power cut) costs at most one
    batch. RAGAS scores every question independently, so batching does not change
    the scores. ``evaluate(records) -> frame``; ``batch_size <= 0`` judges all at
    once. Returns the frame in the order of ``records`` and the total judge seconds
    over all attempts. The caller deletes the checkpoint once the final scores are saved.
    """
    partial_json = partial_csv.with_suffix(".json")
    done = pd.read_csv(partial_csv) if partial_csv.is_file() else pd.DataFrame()
    seconds = json.loads(partial_json.read_text(encoding="utf-8"))["seconds"] if partial_json.is_file() else 0.0
    done_ids = set(done["id"]) if len(done) else set()
    pending = [r for r in records if r["id"] not in done_ids]
    if done_ids:
        print(f"   resuming: {len(done_ids)} question(s) already judged, {len(pending)} to go")
    size = batch_size if batch_size > 0 else max(1, len(pending))
    for start in range(0, len(pending), size):
        started = time.perf_counter()
        batch = evaluate(pending[start:start + size])
        seconds += time.perf_counter() - started
        done = batch if not len(done) else pd.concat([done, batch], ignore_index=True)
        if batch_size > 0:
            _replace_atomically(partial_csv, done.to_csv(index=False))
            _replace_atomically(partial_json, json.dumps({"seconds": seconds}))
    order = [r["id"] for r in records]
    frame = done.set_index("id").loc[order].reset_index() if len(done) else done
    return frame, seconds


def expected_cells(frame: pd.DataFrame, mode: str) -> int:
    """Metric cells that *should* have a score (N/A by design excluded)."""
    if mode == "standalone":
        return 2 * len(frame)  # faithfulness + answer relevancy only
    oos = int((frame["category"] == OUT_OF_SCOPE).sum())
    return 4 * len(frame) - 2 * oos  # retrieval metrics are N/A for Out-of-Scope


def coverage(frame: pd.DataFrame, mode: str) -> dict:
    """Share of expected metric cells with a valid (non-NaN) judge score."""
    expected = expected_cells(frame, mode)
    metrics = ["faithfulness", "answer_relevancy"] if mode == "standalone" else METRICS
    valid = int(frame[metrics].notna().sum().sum())
    return {"valid": valid, "expected": expected, "rate": valid / expected if expected else math.nan}


def merge_coverage(previous: dict, coverages: dict, durations: dict, num_ctx: int) -> dict:
    """coverage.json entries: variants judged now get this run's judge num_ctx and
    duration; variants judged by an earlier invocation keep the values recorded then
    (the judge context window may differ per variant, e.g. 6144 for E4 without
    reranking, whose ten passages do not fit in 4096 tokens)."""
    merged = {}
    for key, cov in coverages.items():
        if math.isnan(durations[key]):
            old = previous.get(key, {})
            merged[key] = {**cov, "minutes": old.get("minutes"), "judge_num_ctx": old.get("judge_num_ctx")}
        else:
            merged[key] = {**cov, "minutes": round(durations[key] / 60, 1), "judge_num_ctx": num_ctx}
    return merged


def summarise(frame: pd.DataFrame) -> dict:
    out = {}
    for metric in METRICS + ["hallucination_rate"]:
        values = frame[metric].dropna()
        out[metric] = {
            "mean": round(values.mean(), 3) if len(values) else None,
            "std": round(values.std(ddof=1), 3) if len(values) > 1 else None,
            "min": round(values.min(), 3) if len(values) else None,
            "max": round(values.max(), 3) if len(values) else None,
            "n": int(len(values)),
        }
    out["context_recall_floor"] = recall_floor(frame)
    if "citation_precision" in frame:
        values = frame["citation_precision"].dropna()
        out["citation_precision"] = {"mean": round(values.mean(), 3) if len(values) else None, "n": int(len(values))}
    if "abstention" in frame:
        out.update(abstention_metrics(frame))
    return out


def fmt(value) -> str:
    return "—" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.2f}"


def cell(summary: dict, metric: str, total: int) -> str:
    """Mean with the number of valid scores when some could not be computed (judge failures)."""
    values = summary[metric]
    text = fmt(values["mean"])
    return text if values["n"] in (0, total) else f"{text} (n={values['n']}/{total})"


def rate_cell(summary: dict, metric: str) -> str:
    values = summary.get(metric) or {}
    if values.get("mean") is None:
        return "—"
    return f"{100 * values['mean']:.0f}% (n={values['n']})"


def language_lines(manifest: dict, frames: dict, languages: dict[str, str]) -> list[str]:
    """False abstention per question language, one row per variant (first experiment label)."""
    rows: dict[str, tuple[str, dict]] = {}
    for spec in manifest["experiments"].values():
        for label, key in spec["variants"].items():
            if key in frames and key not in rows and "abstention" in frames[key]:
                rows[key] = (label, false_abstention_by_language(frames[key], languages))
    if not rows:
        return []
    langs = sorted({lang for _, counts in rows.values() for lang in counts}, key=lambda l: (l != "PT", l))
    lines = [
        "## False abstention by question language (in-scope questions)",
        "",
        "| Configuration | " + " | ".join(langs) + " |",
        "|---|" + "---|" * len(langs),
    ]
    for label, counts in rows.values():
        cells = [
            f"{counts[l][0]}/{counts[l][1]} ({100 * counts[l][0] / counts[l][1]:.0f}%)" if l in counts else "—"
            for l in langs
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines + [""]


def context_window_lines(latency: pd.DataFrame, num_ctx: int | None) -> list[str]:
    """Generator prompts that reached the context window, from run_experiments' latency summary."""
    if "possibly_truncated" not in latency:
        return []
    lines = [
        f"## Generator context window (num_ctx = {num_ctx or '—'})",
        "",
        "- Possibly truncated = answered questions whose prompt plus answer reached num_ctx: Ollama then "
        "drops tokens (prompt truncation, or a context shift in the middle of a long answer). "
        "n/a = the run did not store token counts for this variant.",
        "",
        "| Variant | Answered | Mean prompt tokens | Possibly truncated |",
        "|---|---|---|---|",
    ]
    for _, row in latency.iterrows():
        measured = pd.notna(row["possibly_truncated"])
        lines.append(
            f"| {row['variant']} | {int(row['n_answered'])} | "
            f"{f'{row.mean_prompt_tokens:.0f}' if pd.notna(row.get('mean_prompt_tokens')) else 'n/a'} | "
            f"{f'{int(row.possibly_truncated)}/{int(row.n_answered)}' if measured else 'n/a'} |"
        )
    return lines + [""]


def markdown_report(
    manifest: dict, summaries: dict, frames: dict, latency: dict, languages: dict[str, str] | None = None
) -> str:
    lines = [
        f"# RAGAS results — run {manifest['run_id']}",
        "",
        f"- Generator: `{manifest['models']['llm']}` (temperature {manifest['models']['temperature']}), "
        f"embeddings `{manifest['models']['embedding']}`, reranker `{manifest['models']['reranker']}`",
        f"- Judge: `{manifest.get('ragas', {}).get('judge_model')}`, judge embeddings "
        f"`{manifest.get('ragas', {}).get('embedding_model')}`",
        f"- Questions: {manifest['dataset']['n_questions']} · corpus: {len(manifest['corpus'])} PDF(s) · "
        f"τ_CE {manifest['settings']['similarity_threshold']}, "
        f"τ_cos {manifest['settings'].get('cross_lingual_cosine_threshold', '—')} "
        f"(gate: {manifest['settings'].get('gate', manifest['settings'].get('abstain_below_threshold'))})",
        "- Hallucination rate = 1 − faithfulness (Section 6.1). Retrieval metrics are N/A for Out-of-Scope questions.",
        "- `(n=k/N)`: only k of N questions have a score — the others are N/A (Out-of-Scope retrieval "
        "metrics) or the judge failed to produce a parsable verdict. Per-question values are in "
        "`scores_<variant>.csv`; frequent failures call for a stronger local judge (`--judge-model`).",
        "- OOS abstention = Out-of-Scope questions correctly refused; False abstention = in-scope questions "
        "wrongly refused (pipeline abstention or explicit refusal by the LLM).",
        "- Citation prec. = share of cited page numbers that the generator actually saw (deterministic, no judge; "
        "answers citing pages only). Note: RAGAS answer relevancy is 0 for refusals by design.",
        "- CR (fails = 0) = context recall with the in-scope questions the judge could not score counted "
        "as 0: a lower bound, because judge failures are not missing at random.",
        "",
    ]
    header = (
        "| Configuration | Faithfulness | Answer Rel. | Context Recall | CR (fails = 0) | Context Prec. "
        "| Halluc. rate | OOS abstention | False abstention | Citation prec. | Mean time |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"
    for exp, spec in manifest["experiments"].items():
        lines += [f"## {exp}: {spec['title']}", "", header, sep]
        for label, key in spec["variants"].items():
            s = summaries.get(key)
            if not s:
                continue
            t = latency.get(key)
            total = len(frames[key])
            lines.append(
                f"| {label} | {cell(s, 'faithfulness', total)} | {cell(s, 'answer_relevancy', total)} | "
                f"{cell(s, 'context_recall', total)} | {fmt((s.get('context_recall_floor') or {}).get('mean'))} | "
                f"{cell(s, 'context_precision', total)} | "
                f"{cell(s, 'hallucination_rate', total)} | {rate_cell(s, 'abstention_accuracy_oos')} | "
                f"{rate_cell(s, 'false_abstention_rate_in_scope')} | {rate_cell(s, 'citation_precision')} | "
                f"{t + ' s' if t else '—'} |"
            )
        lines.append("")

    baseline_key = next(iter(manifest["experiments"].get("E1", {}).get("variants", {}).values()), None)
    if baseline_key in frames:
        lines += [
            "## Baseline by category",
            "",
            "| Category | N | Faithfulness | Answer Rel. | Context Recall | Context Prec. | Abstention rate |",
            "|---|---|---|---|---|---|---|",
        ]
        for category, group in frames[baseline_key].groupby("category"):
            abstention = (
                f"{100 * group['abstention'].astype(bool).mean():.0f}%" if "abstention" in group else "—"
            )
            lines.append(
                f"| {category} | {len(group)} | {fmt(group['faithfulness'].mean())} | "
                f"{fmt(group['answer_relevancy'].mean())} | {fmt(group['context_recall'].mean())} | "
                f"{fmt(group['context_precision'].mean())} | {abstention} |"
            )
        lines.append("")
    if languages:
        lines += language_lines(manifest, frames, languages)
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path, help="folder created by run_experiments.py")
    parser.add_argument("--judge-model", default=config.LLM_MODEL, help="local Ollama model used as RAGAS judge")
    parser.add_argument("--embedding-model", default=config.EMBEDDING_MODEL)
    parser.add_argument("--variants", nargs="+", help="evaluate only these variant keys")
    parser.add_argument("--timeout", type=int, default=900, help="seconds per judge call (CPU: keep generous)")
    parser.add_argument("--max-workers", type=int, default=1, help="parallel judge calls (keep 1 on CPU)")
    parser.add_argument("--num-ctx", type=int, default=4096, help="judge context window (6144-8192 for E4 norerank)")
    parser.add_argument("--limit", type=int, help="only the first N questions of each variant (smoke test)")
    parser.add_argument("--out-name", default="ragas", help="output sub-folder of the run (e.g. ragas-smoke)")
    parser.add_argument(
        "--checkpoint-every", type=int, default=5,
        help="save the scores every N questions and resume from them after a crash (0 = judge all at once)",
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="no judging: rebuild the report from saved scores_*.csv, recomputing the judge-free columns",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = args.run_dir / "manifest.json"
    if not manifest_path.is_file():
        print(f"No manifest.json in {args.run_dir}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if not args.report_only:
        status = ollama_manager.ensure_ollama_running()
        missing = ollama_manager.find_missing_models(status.models, [args.judge_model, args.embedding_model])
        if not status.api_available or missing:
            print(f"Ollama not ready (missing: {', '.join(missing) or 'server'}).", file=sys.stderr)
            return 3
        ragas = import_ragas()
        judge = ragas["LLMWrapper"](
            ragas["ChatOllama"](
                model=args.judge_model, temperature=0, base_url=config.OLLAMA_BASE_URL, num_ctx=args.num_ctx
            )
        )
        embeddings = ragas["EmbWrapper"](
            ragas["OllamaEmbeddings"](model=args.embedding_model, base_url=config.OLLAMA_BASE_URL)
        )
        run_config = ragas["RunConfig"](timeout=args.timeout, max_workers=args.max_workers, max_retries=3)

    out_dir = args.run_dir / args.out_name
    out_dir.mkdir(exist_ok=True)
    coverages, durations = {}, {}
    # normalised source_file -> original file name, as shown to the generator
    display_names = {config.normalize_filename(c["file"]): c["file"] for c in manifest.get("corpus", [])}
    variant_files = sorted((args.run_dir / "variants").glob("*.json"))
    frames, summaries, modes, records_by_key = {}, {}, {}, {}
    for path in variant_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = payload["variant"]["key"]
        modes[key] = payload["variant"]["mode"]
        records_by_key[key] = payload["records"]
        if args.report_only or (args.variants and key not in args.variants):
            continue
        records = payload["records"][: args.limit] if args.limit else payload["records"]
        print(f"\n== RAGAS for {key} ({len(records)} questions)")
        mode = payload["variant"]["mode"]
        partial = out_dir / f"partial_{key}.csv"
        frame, durations[key] = judge_in_batches(
            records,
            lambda batch, mode=mode: evaluate_variant(
                batch, mode, ragas, judge, embeddings, run_config, display_names
            ),
            partial,
            args.checkpoint_every,
        )
        coverages[key] = coverage(frame, mode)
        print(
            f"   valid metric cells: {coverages[key]['valid']}/{coverages[key]['expected']} "
            f"({100 * coverages[key]['rate']:.0f}%) in {durations[key] / 60:.1f} min"
        )
        frame.insert(0, "variant", key)
        frame.to_csv(out_dir / f"scores_{key}.csv", index=False, encoding="utf-8")
        partial.unlink(missing_ok=True)  # final scores saved: the checkpoint is no longer needed
        partial.with_suffix(".json").unlink(missing_ok=True)
        frames[key] = frame
        summaries[key] = summarise(frame)
        print(json.dumps({m: summaries[key][m]["mean"] for m in METRICS + ["hallucination_rate"] + ABSTENTION_METRICS}, indent=2))

    if not frames and not args.report_only:
        print("No variants evaluated.", file=sys.stderr)
        return 1

    # Incremental runs (e.g. E1+E5 now, E6 later) and --report-only: include the
    # variants scored by earlier invocations in the same output folder, with the
    # judge-free columns recomputed from the records (current refusal rules).
    for path in sorted(out_dir.glob("scores_*.csv")):
        key = path.stem[len("scores_"):]
        if key in frames or key not in modes:  # already scored now, or not a variant of this run
            continue
        previous = refresh_derived_columns(pd.read_csv(path), records_by_key.get(key, []))
        if args.report_only:
            previous.to_csv(path, index=False, encoding="utf-8")
        frames[key] = previous
        summaries[key] = summarise(previous)
        coverages[key] = coverage(previous, modes.get(key, "rag"))
        durations[key] = math.nan
        print(f"   (included earlier scores for {key})")

    rows = [
        {"variant": key, "metric": metric, **values}
        for key, summary in summaries.items()
        for metric, values in summary.items()
    ]
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8")

    latency_path = args.run_dir / "latency_summary.csv"
    lat = pd.read_csv(latency_path) if latency_path.is_file() else None
    latency = {} if lat is None else {row["variant"]: f"{row['mean_total_s']:.1f}" for _, row in lat.iterrows()}

    manifest["ragas"] = {"judge_model": args.judge_model, "embedding_model": args.embedding_model}
    languages = {r["id"]: r.get("language") for recs in records_by_key.values() for r in recs if r.get("language")}
    report = markdown_report(manifest, summaries, frames, latency, languages)
    coverage_path = out_dir / "coverage.json"
    previous_cov = json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.is_file() else {}
    merged_cov = merge_coverage(previous_cov, coverages, durations, args.num_ctx)
    coverage_lines = [
        "",
        f"## Judge coverage and cost (`{args.judge_model}`)",
        "",
        "| Variant | Questions | Valid metric cells | Coverage | Judge num_ctx | Judge time |",
        "|---|---|---|---|---|---|",
    ] + [
        f"| {k} | {len(frames[k])} | {c['valid']}/{c['expected']} | {100 * c['rate']:.0f}% | "
        f"{c['judge_num_ctx'] or '—'} | {'—' if c['minutes'] is None else str(c['minutes']) + ' min'} |"
        for k, c in merged_cov.items()
    ]
    report += "\n".join(coverage_lines) + "\n"
    if lat is not None:
        window = context_window_lines(lat, manifest["models"].get("llm_num_ctx"))
        report += ("\n" + "\n".join(window)) if window else ""
    # Vector-search diagnostic written by eval/retrieval_diagnostics.py (no judge involved).
    diagnostic = args.run_dir / "retrieval_recall.md"
    if diagnostic.is_file():
        report += "\n" + diagnostic.read_text(encoding="utf-8")
    coverage_path.write_text(json.dumps(merged_cov, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\nWritten: {out_dir / 'summary.md'}, {out_dir / 'summary.csv'} and per-question scores_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
