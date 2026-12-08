"""RAGAS judging in checkpointed batches: a crash costs at most one batch."""

import pandas as pd
import pytest

from tests.test_review_fixes import load_script

evaluate_ragas = load_script("evaluate_ragas")


def make_records(n):
    return [
        {"id": f"Q{i}", "category": "Factual Lookup", "question": f"q{i}", "answer": f"answer {i} [1]",
         "contexts": ["passage"], "ground_truth": "reference", "error": None}
        for i in range(1, n + 1)
    ]


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def to_pandas(self):
        return pd.DataFrame(self.rows)


def fake_ragas(calls, fail_on_call=None):
    """Scores each sample independently (faithfulness = question number / 10), like RAGAS."""

    def evaluate(dataset, metrics, **kwargs):
        calls.append([s["user_input"] for s in dataset])
        if fail_on_call == len(calls):
            raise RuntimeError("power cut")
        return FakeResult([
            {"faithfulness": int(s["user_input"][1:]) / 10, "response_relevancy": 0.5,
             "context_recall": 1.0, "llm_context_precision_with_reference": 0.25}
            for s in dataset
        ])

    return {
        "EvaluationDataset": type("Dataset", (), {"from_list": staticmethod(lambda samples: samples)}),
        "metrics": {name: (lambda name=name: name) for name in evaluate_ragas.METRICS},
        "evaluate": evaluate,
    }


def judge_with(ragas):
    return lambda batch: evaluate_ragas.evaluate_variant(batch, "rag", ragas, None, None, None)


def test_judge_in_batches_resumes_after_a_crash_without_rejudging(tmp_path):
    records = make_records(7)
    partial = tmp_path / "partial_v.csv"
    first_calls = []
    with pytest.raises(RuntimeError):
        evaluate_ragas.judge_in_batches(records, judge_with(fake_ragas(first_calls, fail_on_call=2)), partial, 3)
    assert list(pd.read_csv(partial)["id"]) == ["Q1", "Q2", "Q3"]  # first batch survived the crash

    calls = []
    frame, seconds = evaluate_ragas.judge_in_batches(records, judge_with(fake_ragas(calls)), partial, 3)
    assert calls == [["q4", "q5", "q6"], ["q7"]]  # only the missing questions are judged
    assert list(frame["id"]) == [f"Q{i}" for i in range(1, 8)]
    assert frame["faithfulness"].tolist() == pytest.approx([i / 10 for i in range(1, 8)])
    assert frame["answer_relevancy"].tolist() == pytest.approx([0.5] * 7)
    assert seconds >= 0 and partial.with_suffix(".json").is_file()


def test_judge_in_batches_without_checkpoint_judges_everything_at_once(tmp_path):
    records = make_records(4)
    partial = tmp_path / "partial_v.csv"
    calls = []
    frame, _ = evaluate_ragas.judge_in_batches(records, judge_with(fake_ragas(calls)), partial, 0)
    assert calls == [["q1", "q2", "q3", "q4"]]
    assert not partial.exists()
    assert frame["context_precision"].tolist() == pytest.approx([0.25] * 4)
