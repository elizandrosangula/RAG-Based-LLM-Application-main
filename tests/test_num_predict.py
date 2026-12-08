"""Answer token cap (num_predict): safeguard against repetition loops, added after run final-v1."""

import sys

from src import config, llm
from src.pipeline import RAGPipeline, RetrievalSettings
from tests.test_llm_pipeline import FakeChat
from tests.test_review_fixes import (  # noqa: F401 - pt_collection is a fixture
    EN_QUESTION, MonolingualCrossEncoder, RoutingChat, load_script, pt_collection,
)


def test_answer_cap_is_set_in_config():
    assert config.LLM_NUM_PREDICT == 1024
    assert config.TRANSLATION_NUM_PREDICT == 128


def test_stream_chat_passes_num_predict_only_when_set():
    capped, uncapped, custom = FakeChat(), FakeChat(), FakeChat()
    "".join(llm.stream_chat([{"role": "user", "content": "q"}], chat_fn=capped))
    "".join(llm.stream_chat([{"role": "user", "content": "q"}], chat_fn=uncapped, num_predict=None))
    "".join(llm.stream_chat([{"role": "user", "content": "q"}], chat_fn=custom, num_predict=256))
    assert capped.calls[0]["options"]["num_predict"] == config.LLM_NUM_PREDICT
    assert "num_predict" not in uncapped.calls[0]["options"]
    assert custom.calls[0]["options"]["num_predict"] == 256


def test_translation_uses_the_short_cap():
    chat = FakeChat(tokens=("Qual é a base de dados?",))
    assert llm.translate_query("Which database?", "pt", chat_fn=chat) == "Qual é a base de dados?"
    assert chat.calls[0]["options"]["num_predict"] == config.TRANSLATION_NUM_PREDICT


def test_pipeline_answers_with_the_cap_unless_disabled(pt_collection):
    settings = RetrievalSettings(top_k=4, rerank_top_k=2, cross_lingual_mode="cosine_fallback",
                                 cross_lingual_cosine_threshold=0.05)
    # default (app), disabled (evaluation runner default), explicit value
    for kwargs, expected in (({}, 1024), ({"num_predict": None}, None), ({"num_predict": 64}, 64)):
        chat = RoutingChat()
        pipeline = RAGPipeline(pt_collection, reranker_model=MonolingualCrossEncoder(), chat_fn=chat, **kwargs)
        pipeline.run(EN_QUESTION, settings)
        assert chat.calls[-1]["options"].get("num_predict") == expected

    chat = RoutingChat()
    RAGPipeline(collection=None, chat_fn=chat, num_predict=None).run_standalone("What is the INPI?")
    assert "num_predict" not in chat.calls[-1]["options"]


def test_runner_accepts_an_answer_cap(monkeypatch):
    run_experiments = load_script("run_experiments")
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--dataset", "d.json", "--pdf-dir", "pdfs",
                                      "--llm-num-predict", "512"])
    assert run_experiments.parse_args().llm_num_predict == 512
