"""Blind human verification: reproducible stratified sample and agreement statistics."""

import math

import pandas as pd
import pytest

from tests.test_review_fixes import load_script

human_eval = load_script("human_eval")

CATEGORIES = human_eval.IN_SCOPE_CATEGORIES


def make_records():
    records, n = [], 1
    for category in CATEGORIES:
        for refused in (False, False, True):
            records.append({"id": f"Q{n:02d}", "category": category, "refused": refused})
            n += 1
    for qid in ("Q37", "Q38", "Q39", "Q40"):
        records.append({"id": qid, "category": "Out-of-Scope", "refused": True})
    return records


def test_stratified_sample_is_reproducible_and_balanced():
    records = make_records()
    is_refusal = lambda r: r["refused"]  # noqa: E731
    sample = human_eval.stratified_sample(records, is_refusal, seed=42)
    assert sample == human_eval.stratified_sample(records, is_refusal, seed=42)
    assert len(sample) == 12 and len(set(sample)) == 12
    by_id = {r["id"]: r for r in records}
    for category in CATEGORIES:
        picked = [by_id[i] for i in sample if by_id[i]["category"] == category]
        assert len(picked) == 2 and sorted(r["refused"] for r in picked) == [False, True]
    oos = [i for i in sample if by_id[i]["category"] == "Out-of-Scope"]
    assert len(oos) == 2 and oos[0] in ("Q38", "Q39") and oos[1] in ("Q37", "Q40")


def test_category_without_refusals_gets_two_answered():
    records = [{"id": "A", "category": "Bilingual", "refused": False}, {"id": "B", "category": "Bilingual", "refused": False}]
    sample = human_eval.stratified_sample(records, lambda r: r["refused"], seed=1, oos_off=[], oos_in=[])
    assert sorted(sample) == ["A", "B"]


@pytest.mark.parametrize(("raw", "expected"), [("0,5", 0.5), ("1", 1.0), (" 0 ", 0.0), ("", None), (None, None)])
def test_parse_score_accepts_comma_decimals(raw, expected):
    value = human_eval.parse_score(raw)
    assert math.isnan(value) if expected is None else value == expected


def test_agreement_statistics():
    sheet = pd.DataFrame({
        "id": ["Q1", "Q2", "Q3", "Q4"],
        "human_faithfulness": ["1", "0,5", "0", ""],
        "human_relevancy": ["1", "1", "0", "1"],
    })
    key = pd.DataFrame({
        "id": ["Q1", "Q2", "Q3", "Q4"],
        "judge_faithfulness": [0.9, 0.4, 0.1, 0.8],
        "judge_answer_relevancy": [0.7, 0.9, 0.0, math.nan],
    })
    result = human_eval.agreement(sheet, key)
    f = result["faithfulness"]
    assert f["n"] == 3 and f["spearman"] == 1.0
    assert f["mae"] == pytest.approx((0.1 + 0.1 + 0.1) / 3, abs=1e-3)
    assert f["mean_bias_human_minus_judge"] == pytest.approx((0.1 + 0.1 - 0.1) / 3, abs=1e-3)
    r = result["relevancy"]
    assert r["n"] == 3 and r["large_disagreements"] == []
    assert result["faithfulness"]["invalid_human_values"] == []


def test_agreement_flags_out_of_scale_values_and_large_gaps():
    sheet = pd.DataFrame({"id": ["Q1", "Q2", "Q3"], "human_faithfulness": ["0.7", "1", "0"], "human_relevancy": ["1", "0", "1"]})
    key = pd.DataFrame({"id": ["Q1", "Q2", "Q3"], "judge_faithfulness": [0.7, 0.0, 0.1],
                        "judge_answer_relevancy": [1.0, 0.9, 1.0]})
    result = human_eval.agreement(sheet, key)
    assert result["faithfulness"]["invalid_human_values"] == [0.7]
    assert result["faithfulness"]["large_disagreements"] == ["Q2"]
    assert result["relevancy"]["large_disagreements"] == ["Q2"]


# --------------------------------------------------------------------------- #
# Retrieval sheet (context recall / context precision)                        #
# --------------------------------------------------------------------------- #
def test_retrieval_sample_same_keeps_frozen_in_scope_questions():
    records = make_records()
    frozen = ["Q01", "Q03", "Q39", "Q04", "Q37"]
    assert human_eval.retrieval_sample(records, frozen, "same") == ["Q01", "Q03", "Q04"]


def test_retrieval_sample_disjoint_is_reproducible_and_never_overlaps():
    records = make_records()
    frozen = ["Q01", "Q03", "Q04", "Q06", "Q39", "Q37"]
    sample = human_eval.retrieval_sample(records, frozen, "disjoint", seed=42)
    assert sample == human_eval.retrieval_sample(records, frozen, "disjoint", seed=42)
    assert not set(sample) & set(frozen)
    by_id = {r["id"]: r for r in records}
    assert all(by_id[i]["category"] != "Out-of-Scope" for i in sample)
    for category in CATEGORIES:
        available = sum(r["category"] == category and r["id"] not in frozen for r in records)
        assert sum(by_id[i]["category"] == category for i in sample) == min(2, available)
    with pytest.raises(ValueError):
        human_eval.retrieval_sample(records, frozen, "random")


@pytest.mark.parametrize(
    ("marks", "expected"),
    [([1, 1, 1], 1.0), ([0, 0, 0], 0.0), ([1, 0, 0], 1.0), ([0, 1, 0], 0.5), ([0, 0, 1], 1 / 3),
     ([1, 0, 1], (1 + 2 / 3) / 2), ([1, math.nan, 0], None)],
)
def test_average_precision_matches_ragas_formula(marks, expected):
    value = human_eval.average_precision([float(m) for m in marks])
    assert math.isnan(value) if expected is None else value == pytest.approx(expected)


def test_retrieval_agreement_uses_derived_precision():
    sheet = pd.DataFrame({
        "id": ["Q1", "Q2", "Q3", "Q4"],
        "human_context_recall": ["1", "0,5", "0", "1"],
        "relevant_1": ["1", "0", "0", "1"],
        "relevant_2": ["1", "1", "0", "x"],      # invalid mark -> that row is not scored
        "relevant_3": ["n/a", "0", "0", "0"],
    })
    sheet["human_context_precision"] = human_eval.human_context_precision(sheet)
    assert sheet["human_context_precision"].iloc[:3].tolist() == [1.0, 0.5, 0.0]
    assert math.isnan(sheet["human_context_precision"].iloc[3])
    key = pd.DataFrame({"id": ["Q1", "Q2", "Q3", "Q4"], "judge_context_recall": [1.0, 0.4, 0.1, 1.0],
                        "judge_context_precision": [0.9, 0.6, 0.0, 1.0]})
    result = human_eval.agreement(sheet, key, human_eval.RETRIEVAL_PAIRS,
                                  derived=frozenset({"human_context_precision"}))
    assert result["context_recall"]["n"] == 4 and result["context_recall"]["spearman"] == 1.0
    cp = result["context_precision"]
    assert cp["n"] == 3 and cp["invalid_human_values"] == [] and cp["spearman"] == 1.0
