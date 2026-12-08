"""Refusal detection (evaluate_ragas.is_abstention) and threshold calibration logic."""

import math

import pytest

from tests.test_review_fixes import load_script

evaluate_ragas = load_script("evaluate_ragas")
calibration = load_script("calibrate_thresholds")

LONG_GROUNDED = (
    "O BackOffice atual usa uma base de dados Oracle 8i em HP-UX, com um volume global de cerca de 350 GB de "
    "metadados de processos de vários tipos de direitos [1]. A gestão documental atual é Documentum, também "
    "suportada por uma base de dados Oracle, com aproximadamente 8 milhões de documentos de Marcas e Desenhos [2]. "
    "No entanto, o contexto não especifica a versão exata do sistema operativo."
)


def abstains(answer: str, abstained: bool = False) -> bool:
    return evaluate_ragas.is_abstention({"answer": answer, "abstained": abstained})


# --------------------------------------------------------------------------- #
# False positives: valid answers must not count as abstentions                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "answer",
    [
        "Estas integrações estão fora do âmbito do SISTEMA [1] e são implementadas via MuleESB.",
        "Os direitos de Denominação de Origem estão FORA DO ÂMBITO do projeto [2].",
        "The requirement does not specify a deadline [1].",
        "O requisito não especifica prazo [1]; aplica-se o calendário do INPI.",
        LONG_GROUNDED,  # caveat only after 240 chars, long and cited
    ],
)
def test_valid_answers_are_not_refusals(answer):
    assert len(LONG_GROUNDED) > evaluate_ragas.SHORT_ANSWER_CHARS
    assert abstains(answer) is False


# --------------------------------------------------------------------------- #
# False negatives: explicit refusals must be detected                          #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "answer",
    [
        "The context does not provide this information.",
        "This information is not available in the provided context.",
        "The provided documents do not mention the share price of the INPI.",
        "The answer cannot be determined from the passages.",
        "There is insufficient information to answer.",
        "I do not know.",
        "Não posso responder com base nos documentos fornecidos.",
        "Os documentos não mencionam o preço das ações do INPI.",
        "A informação não consta dos documentos indexados.",
        "Sem informação suficiente para responder a esta pergunta.",
        "A pergunta está fora do âmbito da documentação disponível.",
        "Os documentos fornecidos não contêm informação suficientemente relevante para responder a esta pergunta.",
    ],
)
def test_refusals_are_detected(answer):
    assert abstains(answer) is True


def test_short_uncited_answer_with_late_refusal_counts():
    answer = ("A pergunta refere-se a dados financeiros e a cotações de mercado de um organismo público. " * 3
              + "Os documentos fornecidos não contêm essa informação.")
    assert evaluate_ragas.REFUSAL_HEAD_CHARS < answer.index("não contêm") and len(answer) < 350
    assert abstains(answer) is True
    assert abstains(answer.replace("público.", "público [1].")) is False  # cited -> not a refusal


def test_pipeline_abstention_flag_wins():
    assert abstains("qualquer texto", abstained=True) is True


# --------------------------------------------------------------------------- #
# Threshold sweep / selection / leave-one-out                                 #
# --------------------------------------------------------------------------- #
def test_grids():
    assert calibration.CE_GRID[0] == 0.05 and calibration.CE_GRID[-1] == 0.9 and len(calibration.CE_GRID) == 18
    assert calibration.COS_GRID[0] == 0.25 and calibration.COS_GRID[-1] == 0.79 and len(calibration.COS_GRID) == 28
    assert all(0.25 <= t <= 0.80 for t in calibration.COS_GRID)


def test_sweep_metrics_and_selection():
    rows = calibration.sweep([0.9, 0.8, 0.1], [0.02, 0.3], [0.05, 0.2, 0.5])
    by_tau = {r["threshold"]: r for r in rows}
    assert by_tau[0.05]["in_scope_false_abstention_rate"] == 0 and by_tau[0.05]["oos_abstention_acc"] == 0.5
    assert by_tau[0.5]["oos_abstention_acc"] == 1.0
    assert by_tau[0.5]["balanced_accuracy"] == pytest.approx(((1 - 1 / 3) + 1) / 2)
    assert calibration.select_threshold(rows, "max-balanced")["threshold"] == 0.5
    assert calibration.select_threshold(rows, "zero-far")["threshold"] == 0.05  # no valid question blocked


def test_ties_prefer_lowest_false_abstention_then_middle():
    tied = calibration.select_threshold(calibration.sweep([0.9], [0.1], [0.2, 0.3, 0.4, 0.5, 0.6]), "max-balanced")
    assert tied["threshold"] == 0.4 and tied["tied_range"] == (0.2, 0.6)
    # same balanced accuracy (0.75) at 0.3 (FAR 0) and 0.7 (FAR 0.5): choose 0.3
    rows = calibration.sweep([0.5, 0.9], [0.1, 0.6], [0.3, 0.55, 0.7])
    assert calibration.select_threshold(rows, "max-balanced")["threshold"] == 0.3


def test_leave_one_out_on_separable_scores():
    loo = calibration.leave_one_out([0.8, 0.85, 0.9, 0.95], [0.01, 0.05], calibration.CE_GRID)
    assert loo["n_folds"] == 6
    assert loo["loo_balanced_accuracy"] == 1.0
    assert 0.05 < loo["tau_mean"] < 0.8


def test_calibrate_skips_regime_without_out_of_scope():
    rows = [
        {"regime": "B", "in_scope": True, "best_cosine": 0.6},
        {"regime": "B", "in_scope": True, "best_cosine": 0.7},
        {"regime": "A", "in_scope": True, "best_cosine": 0.5},
        {"regime": "A", "in_scope": False, "best_cosine": 0.3},
    ]
    assert calibration.calibrate(rows, "B", "best_cosine", calibration.COS_GRID) is None
    result = calibration.calibrate(rows, "A", "best_cosine", calibration.COS_GRID)
    assert result["n_in_scope"] == 1 and result["n_oos"] == 1
    assert not math.isnan(result["selected"]["balanced_accuracy"])


# --------------------------------------------------------------------------- #
# OOS subtypes: layer 1 optimised on off-domain, layer 2 diagnostic in-domain #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ({"category": "In-Scope"}, None),
        ({"category": "Out-of-Scope", "oos_type": "in_domain"}, "in_domain"),
        ({"category": "Out-of-Scope", "oos_type": "off_domain"}, "off_domain"),
        ({"category": "Out-of-Scope (In-Domain)"}, "in_domain"),
        ({"category": "Out-of-Scope (Off-Domain)"}, "off_domain"),
        ({"category": "Out-of-Scope"}, "off_domain"),  # untyped OOS -> off-domain
    ],
)
def test_oos_type(question, expected):
    assert calibration.oos_type(question) == expected
    assert calibration.is_out_of_scope(question) is (expected is not None)


def test_layer1_ignores_in_domain_oos_and_layer2_reports_them():
    rows = (
        [{"id": f"I{i}", "regime": "A", "in_scope": True, "oos_type": None, "best_score": s}
         for i, s in enumerate([0.9, 0.85, 0.7])]
        + [{"id": "OFF1", "regime": "A", "in_scope": False, "oos_type": "off_domain", "best_score": 0.01},
           {"id": "OFF2", "regime": "A", "in_scope": False, "oos_type": "off_domain", "best_score": 0.03},
           {"id": "IN1", "regime": "A", "in_scope": False, "oos_type": "in_domain", "best_score": 0.97},
           {"id": "IN2", "regime": "A", "in_scope": False, "oos_type": "in_domain", "best_score": 0.02}]
    )
    result = calibration.calibrate(rows, "A", "best_score", calibration.CE_GRID)
    assert result["n_oos"] == 2  # only off-domain questions drive the optimisation
    assert result["selected"]["balanced_accuracy"] == 1.0  # an in-domain 0.97 would make this impossible
    assert result["in_domain"]["n"] == 2
    assert result["in_domain"]["blocked_rate"] == 0.5
    assert result["in_domain"]["scores"] == {"IN1": 0.97, "IN2": 0.02}


def test_calibration_set_is_disjoint_from_evaluation_dataset():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    calib_path, test_path = root / "eval" / "calibration_set.json", root / "eval" / "dataset.json"
    if not (calib_path.is_file() and test_path.is_file()):
        pytest.skip("private datasets not present (they are not versioned)")
    calib = json.loads(calib_path.read_text(encoding="utf-8"))["questions"]
    test = json.loads(test_path.read_text(encoding="utf-8"))["questions"]
    assert not {q["question"].strip().lower() for q in calib} & {q["question"].strip().lower() for q in test}
    assert not {q["id"] for q in calib} & {q["id"] for q in test}


# --------------------------------------------------------------------------- #
# Frozen thresholds: the zero-far policy reproduces config deterministically  #
# --------------------------------------------------------------------------- #
# Best scores recorded in calibration_20261205-091622 (eval/calibration_set.json):
# numbers only, (in-scope, off-domain OOS) per regime and prefix setting.
CALIBRATION_SCORES = {
    (False, "A"): ([0.567, 0.963, 0.994, 0.998, 0.993, 0.991, 0.998, 0.999], [0.001, 0.001, 0.692, 0.025, 0.022]),
    (True, "A"): ([0.734, 0.963, 0.528, 0.998, 0.993, 0.995, 0.998, 0.999], [0.027, 0.003, 0.692, 0.174, 0.007]),
    (True, "B"): ([0.640, 0.655, 0.595, 0.561, 0.602, 0.671, 0.635, 0.601], [0.518, 0.470, 0.510, 0.500, 0.534]),
}


@pytest.mark.parametrize(
    ("key", "grid", "expected"),
    [
        ((False, "A"), calibration.CE_GRID, "CALIBRATED_CE_THRESHOLD_NO_PREFIXES"),
        ((True, "A"), calibration.CE_GRID, "CALIBRATED_CE_THRESHOLD"),
        ((True, "B"), calibration.COS_GRID, "CALIBRATED_COSINE_THRESHOLD"),
    ],
)
def test_zero_far_policy_reproduces_frozen_thresholds(key, grid, expected):
    from src import config

    in_scope, oos = CALIBRATION_SCORES[key]
    selected = calibration.select_threshold(calibration.sweep(in_scope, oos, grid), "zero-far")
    assert selected["threshold"] == getattr(config, expected)
    assert selected["in_scope_false_abstention_rate"] == 0
    assert config.CALIBRATION_POLICY == "zero-far"


def test_max_balanced_policy_is_driven_by_one_outlier():
    """Documents why zero-far was adopted: one off-domain outlier (0.692) pushes
    max-balanced to τ=0.80, which blocks a valid question."""
    in_scope, oos = CALIBRATION_SCORES[(False, "A")]
    selected = calibration.select_threshold(calibration.sweep(in_scope, oos, calibration.CE_GRID), "max-balanced")
    assert selected["threshold"] == 0.8 and selected["in_scope_false_abstention_rate"] > 0


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        calibration.select_threshold(calibration.sweep([0.9], [0.1], [0.5]), "magic")


# --------------------------------------------------------------------------- #
# Judge coverage                                                              #
# --------------------------------------------------------------------------- #
def test_judge_coverage_excludes_na_by_design():
    import pandas as pd

    frame = pd.DataFrame(
        [
            {"category": "Factual Lookup", "faithfulness": 1.0, "answer_relevancy": 0.8,
             "context_recall": math.nan, "context_precision": 1.0},
            {"category": "Out-of-Scope", "faithfulness": 1.0, "answer_relevancy": math.nan,
             "context_recall": math.nan, "context_precision": math.nan},
        ]
    )
    rag = evaluate_ragas.coverage(frame, "rag")
    assert (rag["valid"], rag["expected"]) == (4, 6)  # OOS retrieval metrics are not expected
    standalone = evaluate_ragas.coverage(frame, "standalone")
    assert (standalone["valid"], standalone["expected"]) == (3, 4)


# --------------------------------------------------------------------------- #
# Judge context = generator context (citation labels)                        #
# --------------------------------------------------------------------------- #
def test_judge_sees_the_same_labelled_passages_as_the_generator():
    from src import llm
    from src.vectorstore import RetrievedChunk

    record = {
        "contexts": ["Preço Base: 590 591,05 EUR.", "Outro texto."],
        "context_sources": [{"source_file": "input_pdf", "page": 3}, {"source_file": "input_pdf", "page": 30}],
    }
    names = {"input_pdf": "input.pdf"}
    judged = evaluate_ragas.judge_contexts(record, names)
    assert judged == [
        "[1] Document: input.pdf | Page: 3\nPreço Base: 590 591,05 EUR.",
        "[2] Document: input.pdf | Page: 30\nOutro texto.",
    ]
    # identical to what the generator received (llm.format_context), passage by passage
    chunks = [
        RetrievedChunk(id=f"c{i}", text=t, metadata={"source_file": "input_pdf", "file_name": "input.pdf", "page": s["page"]})
        for i, (t, s) in enumerate(zip(record["contexts"], record["context_sources"]))
    ]
    assert llm.format_context(chunks).split("\n\n---\n\n") == judged


def test_judge_contexts_fall_back_to_bare_passages_without_sources():
    record = {"contexts": ["a", "b"], "context_sources": []}  # e.g. E5 standalone records
    assert evaluate_ragas.judge_contexts(record, {}) == ["a", "b"]


# --------------------------------------------------------------------------- #
# Passive-voice refusals, citation precision, judge-free report refresh       #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "answer",
    [
        "O servidor aplicacional utilizado na arquitetura padrão de produção do SP BO não é especificado "
        "explicitamente nos documentos fornecidos.",
        "O requisito [REQ032] não é mencionado explicitamente nos documentos fornecidos.",
        "The load balancing technology is not mentioned in the provided documents.",
        "This is not explicitly specified in the context.",
    ],
)
def test_passive_voice_refusals_are_detected(answer):
    assert abstains(answer) is True


def test_passive_negation_about_content_is_not_a_refusal():
    assert abstains("A versão não é especificada no requisito [1], mas aplica-se a R6 [2].") is False


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Preço: 590 591,05 EUR.\nSources:\ninput.pdf | Page: 1\ninput.pdf | Page: 3", 1.0),
        ("Segundo o documento input.pdf, página 5, existem 703.674 processos.", 0.0),  # saw page 31
        ("Ver [1, p. 3] e pág. 99.", 0.5),
        ("Resposta sem citação de páginas.", None),
    ],
)
def test_citation_precision(answer, expected):
    record = {"answer": answer, "context_sources": [{"source_file": "input_pdf", "page": p} for p in (1, 3, 31)]}
    value = evaluate_ragas.citation_precision(record)
    assert math.isnan(value) if expected is None else value == expected


def test_refresh_derived_columns_uses_current_rules():
    import pandas as pd

    frame = pd.DataFrame([{"id": "Q04", "category": "Factual Lookup", "abstention": False}])
    records = [{"id": "Q04", "answer": "O servidor não é especificado explicitamente nos documentos fornecidos.",
                "abstained": False, "context_sources": [{"source_file": "input_pdf", "page": 14}]}]
    refreshed = evaluate_ragas.refresh_derived_columns(frame, records)
    assert bool(refreshed.loc[0, "abstention"]) is True
    assert math.isnan(refreshed.loc[0, "citation_precision"])


@pytest.mark.parametrize(
    "answer",
    [
        "Não há nenhuma previsão meteorológica mencionada nos documentos fornecidos.",
        "There is no share price information mentioned in the provided documents.",
    ],
)
def test_existential_refusals_are_detected(answer):
    assert abstains(answer) is True


def test_existential_negation_about_content_is_not_a_refusal():
    assert abstains("Não há limite de utilizadores definido para o sistema [1].") is False
