"""Generator context window: a prompt plus a long answer that reach num_ctx count as truncated."""

import pandas as pd
import pytest

from src.llm import possibly_truncated
from tests.test_review_fixes import load_script


@pytest.mark.parametrize(
    ("prompt", "completion", "expected"),
    [
        (1500, 200, False),
        (4041, 54, False),   # 4095 tokens: just fits
        (4031, 102, True),   # the answer overflowed the window (context shift)
        (1821, 4713, True),  # runaway answer
        (4090, 0, True),     # the prompt alone filled the window (Ollama truncated it)
        (None, 5, False),    # no token counts reported
    ],
)
def test_possibly_truncated_counts_prompt_plus_answer(prompt, completion, expected):
    assert possibly_truncated(prompt, completion, 4096) is expected


def record(qid, prompt=None, completion=None, abstained=False, stored_flag=False):
    usage = None if prompt is None else {
        "prompt_tokens": prompt, "completion_tokens": completion, "num_ctx": 4096, "possibly_truncated": stored_flag,
    }
    return {"id": qid, "category": "Factual Lookup", "abstained": abstained, "error": None, "llm_usage": usage,
            "timings": {"retrieval_ms": 10.0, "rerank_ms": 5.0, "generation_ms": 900.0, "total_s": 1.0}}


def test_write_latency_recomputes_the_flag_and_reports_missing_counts_as_unknown(tmp_path):
    run_experiments = load_script("run_experiments")
    run_experiments.write_latency(tmp_path, {
        # recorded with the earlier prompt-only flag (False): the overflowing answer is now counted
        "measured": [record("Q1", 4031, 102), record("Q2", 1000, 50), record("Q3", 4000, 0, abstained=True)],
        "old_run": [record("Q1"), record("Q2")],  # no token counts stored
    })
    rows = pd.read_csv(tmp_path / "latency_summary.csv").set_index("variant")
    assert rows.loc["measured", "possibly_truncated"] == 1
    assert rows.loc["measured", "mean_prompt_tokens"] == round((4031 + 1000) / 2)
    assert pd.isna(rows.loc["old_run", "possibly_truncated"])
    assert pd.isna(rows.loc["old_run", "mean_prompt_tokens"])

    evaluate_ragas = load_script("evaluate_ragas")
    lines = evaluate_ragas.context_window_lines(pd.read_csv(tmp_path / "latency_summary.csv"), 4096)
    assert lines[0] == "## Generator context window (num_ctx = 4096)"
    assert "| measured | 2 | 2516 | 1/2 |" in lines
    assert "| old_run | 2 | n/a | n/a |" in lines
