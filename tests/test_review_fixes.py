"""Tests for the fixes agreed in the cross-review (unit splitting, overlap ids,
clean reranker input, language detection, abstention text, nomic task prefixes,
cross-lingual modes, manifest merge and abstention metrics)."""

import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from src import config, ingestion, reranker, vectorstore
from src.pipeline import RAGPipeline, RetrievalSettings, abstention_message, detect_language, looks_portuguese
from tests.conftest import FakeEmbeddingFunction, make_result
from tests.test_ingestion import CADERNO_LIKE_PAGE

ROOT = Path(__file__).resolve().parent.parent


def load_script(name: str):
    """Import a script from eval/ (not a package) so its helpers can be tested."""
    module_name = f"eval_script_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "eval" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # required by dataclasses with postponed annotations
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- #
# 1. Unit splitting: wrapped "o SISTEMA" lines vs. real "o" sub-bullets       #
# --------------------------------------------------------------------------- #
def test_wrapped_lines_starting_with_o_are_not_split():
    text = (
        "• Os desenvolvimentos devem respeitar a estrutura em que\n"
        "o SISTEMA assenta e as regras definidas pelo\n"
        "o INPI para a migração dos dados. [REQ072]"
    )
    units = ingestion.split_into_units(text)
    assert len(units) == 1
    assert units[0].endswith("[REQ072]")


def test_real_o_sub_bullets_start_units():
    # PyMuPDF prints Word sub-bullets alone on their line, text on the next line.
    text = (
        "Os direitos considerados são:\n"
        "o \n"
        "Marcas nacionais e internacionais [REQ010]\n"
        "o \n"
        "Desenhos ou modelos [REQ011]\n"
        "o Logótipos e recompensas [REQ012]"
    )
    units = ingestion.split_into_units(text)
    assert units == [
        "Os direitos considerados são:",
        "o\nMarcas nacionais e internacionais [REQ010]",
        "o\nDesenhos ou modelos [REQ011]",
        "o Logótipos e recompensas [REQ012]",
    ]


def test_inline_o_bullet_after_list_signal():
    units = ingestion.split_into_units("Inclui:\no Marcas artesanais\no Logótipos")
    assert units == ["Inclui:", "o Marcas artesanais", "o Logótipos"]


# --------------------------------------------------------------------------- #
# 2. Overlap tail does not leak identifiers into req_ids                      #
# --------------------------------------------------------------------------- #
def test_overlap_tail_does_not_leak_identifiers():
    result = make_result("caderno.pdf", [CADERNO_LIKE_PAGE], chunk_size=400, chunk_overlap=60)
    owners = Counter(i for c in result.chunks for i in c.metadata["req_ids"].split(",") if i)
    in_text = Counter(i for c in result.chunks for i in re.findall(r"REQ\d{3}", c.page_content))
    expected = {f"REQ{n:03d}" for n in range(41, 53)}
    assert set(owners) == expected and all(count == 1 for count in owners.values())
    assert any(in_text[i] > 1 for i in expected), "the overlap should duplicate some identifier in the text"


@pytest.mark.parametrize("preserve_ids", [True, False])
def test_splitter_overlap_inside_long_units_does_not_duplicate_owners(preserve_ids):
    # A single unit longer than chunk_size with no "." separators: the splitter
    # cuts on spaces and its 40-char overlap copies identifiers into the next piece.
    long_unit = " ".join(f"texto do requisito numero {n} com detalhe [REQ{n:03d}]" for n in range(1, 13))
    result = make_result(
        "long.pdf", [long_unit], chunk_size=150, chunk_overlap=40, preserve_ids=preserve_ids
    )
    owners = Counter(i for c in result.chunks for i in c.metadata["req_ids"].split(",") if i)
    in_text = Counter(i for c in result.chunks for i in re.findall(r"REQ\d{3}", c.page_content))
    expected = {f"REQ{n:03d}" for n in range(1, 13)}
    assert set(owners) == expected and all(count == 1 for count in owners.values())
    assert any(count > 1 for count in in_text.values())


# --------------------------------------------------------------------------- #
# 3. Cross-encoder receives the text without the source prefix                #
# --------------------------------------------------------------------------- #
def test_rerank_sends_clean_text_to_cross_encoder():
    class Recorder:
        pairs = None

        def predict(self, pairs, **kwargs):
            Recorder.pairs = pairs
            return [1.0 for _ in pairs]

    chunk = vectorstore.RetrievedChunk(
        id="a_page_2_0", text="Document: a_pdf Page: 2 Texto do requisito [REQ001]", metadata={"page": 2}
    )
    reranker.rerank(Recorder(), "q", [chunk])
    assert Recorder.pairs == [("q", "Texto do requisito [REQ001]")]


# --------------------------------------------------------------------------- #
# 4-5. Language detection and abstention message                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("How do SLA requirements from the caderno de encargos relate to monitoring?", "en"),
        ("What does the caderno de encargos say about [REQ042]?", "en"),
        ("Que tecnologia de base de dados usa o BackOffice?", "pt"),
        ("Quais são os entregáveis da Release R3?", "pt"),
        ("O que especifica o [REQ042]?", "pt"),
    ],
)
def test_detect_language_by_marker_counts(text, expected):
    assert detect_language(text) == expected
    assert looks_portuguese(text) is (expected == "pt")


@pytest.mark.parametrize("question", ["Qual é a previsão do tempo?", "What is the share price?"])
def test_abstention_message_is_short_and_has_no_numbers(question):
    message = abstention_message(question)
    assert not re.search(r"\d", message)
    assert len(message) < 160
    assert ("Os documentos fornecidos" in message) is looks_portuguese(question)


# --------------------------------------------------------------------------- #
# 6. nomic-embed-text task prefixes                                           #
# --------------------------------------------------------------------------- #
class FakeResponse:
    status_code = 200

    def __init__(self, vector):
        self._vector = vector

    def json(self):
        return {"embedding": self._vector}


def patched_client(monkeypatch, use_task_prefixes: bool):
    client = vectorstore.OllamaEmbeddingClient(use_task_prefixes=use_task_prefixes)
    prompts: list[str] = []
    fake = FakeEmbeddingFunction()

    def fake_post(url, json):
        prompts.append(json["prompt"])
        text = json["prompt"].replace(config.NOMIC_DOCUMENT_PREFIX, "").replace(config.NOMIC_QUERY_PREFIX, "")
        return FakeResponse([float(x) for x in fake([text])[0]])  # Ollama returns a JSON list

    monkeypatch.setattr(client._client, "post", fake_post)
    return client, prompts


def test_task_prefixes_only_affect_the_embedded_text(monkeypatch, chroma_client):
    embedder, prompts = patched_client(monkeypatch, use_task_prefixes=True)
    collection = vectorstore.get_collection(chroma_client, name="prefixed", embedding_function=embedder)
    vectorstore.upsert_document(collection, make_result("caderno.pdf", ["• Oracle 8i [REQ072]"]), embedder=embedder)

    assert prompts and all(p.startswith("search_document: Document: caderno_pdf") for p in prompts)
    stored = collection.get(include=["documents", "metadatas"])
    assert all(d.startswith("Document: caderno_pdf") for d in stored["documents"])
    assert all(md["task_prefixes"] is True for md in stored["metadatas"])

    results = vectorstore.query(collection, "Oracle", embedder=embedder)
    assert prompts[-1] == "search_query: Oracle" and results


def test_vectors_with_and_without_prefixes_are_never_mixed(monkeypatch, chroma_client):
    with_prefix, _ = patched_client(monkeypatch, use_task_prefixes=True)
    without_prefix, prompts = patched_client(monkeypatch, use_task_prefixes=False)
    collection = vectorstore.get_collection(chroma_client, name="mix", embedding_function=without_prefix)
    result = make_result("caderno.pdf", ["• Oracle 8i [REQ072]"])
    assert vectorstore.upsert_document(collection, result, embedder=with_prefix).status == "added"
    report = vectorstore.upsert_document(collection, result, embedder=without_prefix)
    assert report.status == "replaced"
    assert prompts and not any(p.startswith("search_") for p in prompts)


# --------------------------------------------------------------------------- #
# 7. Cross-lingual modes                                                      #
# --------------------------------------------------------------------------- #
PT_PAGES = [
    "• A base de dados do BackOffice é Oracle Enterprise Edition. [REQ072]",
    "• O motor de pesquisa de conteúdos do BackOffice é ElasticSearch. [REQ073]",
    "• O balanceamento de carga usa Apache HTTP Server. [REQ074]",
    "• A gestão documental usa Documentum através de CMIS. [REQ075]",
]
EN_QUESTION = "Which database technology does the BackOffice use with Oracle?"
PT_TRANSLATION = "Qual é a tecnologia de base de dados Oracle do BackOffice?"


class MonolingualCrossEncoder:
    """Like ms-marco-MiniLM: meaningless (very low) scores when languages differ."""

    def predict(self, pairs, **kwargs):
        scores = []
        for question, text in pairs:
            if detect_language(question) != detect_language(text):
                scores.append(-6.0)
                continue
            q = {w for w in re.findall(r"\w+", question.lower()) if len(w) > 3}
            shared = len(q & set(re.findall(r"\w+", text.lower())))
            scores.append(4.0 * shared - 6.0 if shared else -6.0)
        return scores


class RoutingChat:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        translating = "translate" in kwargs["messages"][0]["content"].lower()
        for token in ([PT_TRANSLATION] if translating else ["Resposta [1]."]):
            yield {"message": {"content": token}, "done": False}
        yield {"message": {"content": ""}, "done": True}


@pytest.fixture
def pt_collection(collection):
    vectorstore.upsert_document(collection, make_result("caderno.pdf", PT_PAGES))
    return collection


def settings(mode: str, **kwargs) -> RetrievalSettings:
    return RetrievalSettings(top_k=4, rerank_top_k=2, cross_lingual_mode=mode, **kwargs)


def test_cross_lingual_off_reproduces_the_original_problem(pt_collection):
    chat = RoutingChat()
    pipeline = RAGPipeline(pt_collection, reranker_model=MonolingualCrossEncoder(), chat_fn=chat)
    prepared = pipeline.run(EN_QUESTION, settings("off")).prepared
    assert prepared.abstained and not prepared.cross_lingual
    assert (prepared.query_language, prepared.docs_language) == ("en", "pt")
    assert chat.calls == []


def test_cosine_fallback_uses_cosine_order_and_gate(pt_collection):
    chat = RoutingChat()
    pipeline = RAGPipeline(pt_collection, reranker_model=MonolingualCrossEncoder(), chat_fn=chat)
    result = pipeline.run(EN_QUESTION, settings("cosine_fallback", cross_lingual_cosine_threshold=0.05))
    prepared = result.prepared
    assert not prepared.abstained and prepared.cross_lingual
    assert prepared.cross_lingual_strategy == "cosine_fallback"
    assert [c.id for c in prepared.context_chunks] == [c.id for c in prepared.retrieved[:2]]
    assert {s.chunk.id for s in prepared.rerank.scored if s.selected} == {c.id for c in prepared.context_chunks}
    assert prepared.confidence == "N/A" and prepared.best_score is None
    assert len(chat.calls) == 1 and EN_QUESTION in chat.calls[0]["messages"][1]["content"]
    assert result.to_record()["cross_lingual"] is True

    strict = pipeline.run(EN_QUESTION, settings("cosine_fallback", cross_lingual_cosine_threshold=0.99)).prepared
    assert strict.abstained and strict.confidence == "Low"


def test_translate_mode_retrieves_with_translation_but_answers_original(pt_collection):
    chat = RoutingChat()
    pipeline = RAGPipeline(pt_collection, reranker_model=MonolingualCrossEncoder(), chat_fn=chat)
    prepared = pipeline.run(EN_QUESTION, settings("translate")).prepared
    assert prepared.translated_query == PT_TRANSLATION
    assert prepared.cross_lingual_strategy == "translate" and not prepared.abstained
    assert prepared.confidence == "High" and prepared.timings.translation_ms > 0
    translation_call, answer_call = chat.calls
    assert translation_call["options"] == {
        "temperature": 0.0, "num_ctx": config.LLM_NUM_CTX, "num_predict": config.TRANSLATION_NUM_PREDICT
    }
    assert answer_call["options"] == {
        "temperature": config.LLM_TEMPERATURE, "num_ctx": config.LLM_NUM_CTX, "num_predict": config.LLM_NUM_PREDICT
    }
    assert EN_QUESTION in answer_call["messages"][1]["content"]
    assert PT_TRANSLATION not in answer_call["messages"][1]["content"]


def test_answer_language_is_explicit_in_the_prompt(pt_collection):
    chat = RoutingChat()
    pipeline = RAGPipeline(pt_collection, reranker_model=MonolingualCrossEncoder(), chat_fn=chat)
    pipeline.run(EN_QUESTION, settings("cosine_fallback", cross_lingual_cosine_threshold=0.05))
    assert "Write the answer in English" in chat.calls[-1]["messages"][1]["content"]
    pipeline.run(PT_TRANSLATION, settings("cosine_fallback"))
    assert "Escreve a resposta em português europeu" in chat.calls[-1]["messages"][1]["content"]


def test_same_language_question_is_not_cross_lingual(pt_collection):
    pipeline = RAGPipeline(pt_collection, reranker_model=MonolingualCrossEncoder(), chat_fn=RoutingChat())
    prepared = pipeline.run(PT_TRANSLATION, settings("cosine_fallback")).prepared
    assert not prepared.cross_lingual and prepared.confidence == "High"


def test_invalid_cross_lingual_mode_rejected():
    with pytest.raises(ValueError):
        RetrievalSettings(cross_lingual_mode="magic")


# --------------------------------------------------------------------------- #
# 8. Evaluation: manifest merge on resume and abstention metrics              #
# --------------------------------------------------------------------------- #
def test_manifest_merge_keeps_previous_experiments():
    run_experiments = load_script("run_experiments")
    previous = {
        "created_at": "2026-12-01T10:00:00+00:00",
        "experiments": {"E1": {"title": "Baseline", "variants": {"Baseline": "base"}}},
        "variants": {"base": {"chunk_size": 1500}},
        "settings": {"similarity_threshold": 0.35},
        "dataset": {"sha256": "abc"},
    }
    current = {
        "created_at": "2026-12-02T10:00:00+00:00",
        "experiments": {"E6": {"title": "Mitigations", "variants": {"Prefixes": "base_tp"}}},
        "variants": {"base_tp": {"use_task_prefixes": True}},
        "settings": {"similarity_threshold": 0.2},
        "dataset": {"sha256": "abc"},
    }
    merged = run_experiments.merge_manifest(previous, current)
    assert set(merged["experiments"]) == {"E1", "E6"}
    assert set(merged["variants"]) == {"base", "base_tp"}
    assert merged["created_at"] == previous["created_at"] and merged["updated_at"] == current["created_at"]
    assert merged["settings"] == current["settings"]
    assert merged["settings_history"][0]["settings"] == previous["settings"]
    assert run_experiments.merge_manifest(None, current) is current


def test_e6_variants_have_distinct_keys():
    run_experiments = load_script("run_experiments")
    keys = list(run_experiments.EXPERIMENTS["E6"]["variants"].values())
    assert len({v.key for v in keys}) == 4
    assert run_experiments.BASELINE.key == "cs1500_ov100_k10_r3_rerank"  # unchanged: old runs stay comparable


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Os documentos fornecidos não contêm esta informação.", True),
        ("I don't have access to real-time weather data.", True),
        ("The provided documents do not contain sufficiently relevant information.", True),
        ("O BackOffice usa Oracle 8i [1]. Não há limite de utilizadores.", False),
        ("The BackOffice uses Oracle 8i [1].", False),
        # final-v1 misses: Q33 (E1), Q09 (+ prefixes), Q09/Q39 (E4 without reranking)
        ("None of the provided documents contain information about the security clearance level.", True),
        ("O texto não menciona explicitamente o motor de pesquisa de conteúdos utilizado no back-end.", True),
        ("O passageo [6] Document: input.pdf | Page: 36 não menciona explicitamente o motor de pesquisa.", True),
        ("Não há nenhuma informação sobre previsão meteorológica para Lisboa no contexto fornecido.", True),
        # partial answers are not refusals (Q03, + gate + cosine fallback)
        ("O sistema atual (legado) utiliza uma base de dados chamada X e o novo sistema SP BO não especifica "
         "explicitamente qual é a base de dados utilizada.", False),
    ],
)
def test_refusal_detection(answer, expected):
    evaluate_ragas = load_script("evaluate_ragas")
    assert evaluate_ragas.is_abstention({"answer": answer, "abstained": False}) is expected


def test_abstention_metrics():
    evaluate_ragas = load_script("evaluate_ragas")
    frame = pd.DataFrame(
        [
            {"category": "Out-of-Scope", "abstention": True, "error": None},
            {"category": "Out-of-Scope", "abstention": False, "error": None},
            {"category": "Bilingual", "abstention": True, "error": None},
            {"category": "Factual Lookup", "abstention": False, "error": None},
            {"category": "Factual Lookup", "abstention": False, "error": None},
            {"category": "Factual Lookup", "abstention": True, "error": "LLM failed"},  # ignored
        ]
    )
    metrics = evaluate_ragas.abstention_metrics(frame)
    assert metrics["abstention_accuracy_oos"] == {"mean": 0.5, "n": 2}
    assert metrics["false_abstention_rate_in_scope"] == {"mean": 0.333, "n": 3}


def test_recall_floor_counts_judge_failures_as_zero_on_in_scope_questions_only():
    evaluate_ragas = load_script("evaluate_ragas")
    nan = float("nan")
    frame = pd.DataFrame(
        {
            "category": ["Factual Lookup", "Factual Lookup", "Bilingual", "Out-of-Scope"],
            "context_recall": [1.0, 0.5, nan, nan],  # judge failed on the Bilingual question; OOS is N/A
        }
    )
    assert evaluate_ragas.recall_floor(frame) == {"mean": 0.5, "n": 3}
    standalone = pd.DataFrame({"category": ["Factual Lookup"], "context_recall": [nan]})
    assert evaluate_ragas.recall_floor(standalone) == {"mean": None, "n": 0}


def test_false_abstention_by_language_ignores_oos_and_failed_questions():
    evaluate_ragas = load_script("evaluate_ragas")
    frame = pd.DataFrame(
        [
            {"id": "Q1", "category": "Factual Lookup", "abstention": True, "error": None},
            {"id": "Q2", "category": "Factual Lookup", "abstention": False, "error": None},
            {"id": "Q3", "category": "Bilingual", "abstention": True, "error": None},
            {"id": "Q4", "category": "Bilingual", "abstention": True, "error": "LLM failed"},  # ignored
            {"id": "Q5", "category": "Out-of-Scope", "abstention": True, "error": None},  # not in-scope
        ]
    )
    languages = {"Q1": "PT", "Q2": "PT", "Q3": "EN", "Q4": "EN", "Q5": "EN"}
    assert evaluate_ragas.false_abstention_by_language(frame, languages) == {"PT": (1, 2), "EN": (1, 1)}
    manifest = {"experiments": {"E4": {"title": "Reranking", "variants": {"With reranking": "v1"}}}}
    lines = evaluate_ragas.language_lines(manifest, {"v1": frame}, languages)
    assert lines[2] == "| Configuration | PT | EN |"
    assert lines[4] == "| With reranking | 1/2 (50%) | 1/1 (100%) |"


# --------------------------------------------------------------------------- #
# Experiment design: E1–E5 = dissertation prototype, E6 = progressive ablation #
# --------------------------------------------------------------------------- #
def test_e1_to_e5_reproduce_the_dissertation_prototype():
    rx = load_script("run_experiments")
    for exp in ("E1", "E2", "E3", "E4", "E5"):
        for variant in rx.EXPERIMENTS[exp]["variants"].values():
            assert not variant.use_task_prefixes and variant.cross_lingual_mode == "off"
            assert variant.abstain_below_threshold is False and "_gate" not in variant.key


def test_e6_progressive_ablation():
    rx = load_script("run_experiments")
    baseline, prefixes, gated_cos, gated_tr = rx.EXPERIMENTS["E6"]["variants"].values()
    assert baseline is rx.BASELINE
    assert prefixes.use_task_prefixes and not prefixes.abstain_below_threshold
    assert (gated_cos.cross_lingual_mode, gated_cos.abstain_below_threshold) == ("cosine_fallback", True)
    assert (gated_tr.cross_lingual_mode, gated_tr.abstain_below_threshold) == ("translate", True)
    assert gated_cos.key.endswith("_tp_xlcos_gate") and gated_tr.key.endswith("_tp_xltr_gate")


def test_run_variant_passes_the_variant_gate_and_frozen_thresholds():
    import argparse

    rx = load_script("run_experiments")

    class Recorder:
        settings = []

        def run(self, question, settings):
            Recorder.settings.append(settings)
            raise rx.LLMError("stop here")  # recorded as an error record, the loop continues

    args = argparse.Namespace(threshold=0.12, cross_lingual_cosine_threshold=0.57)
    question = [{"id": "Q1", "category": "Factual Lookup", "question": "q", "ground_truth": "g"}]
    gated = rx.EXPERIMENTS["E6"]["variants"]["+ calibrated gate + cosine fallback"]
    for variant, expected in ((rx.BASELINE, False), (gated, True)):
        records = rx.run_variant(variant, question, Recorder(), args, {})
        assert records[0]["error"] == "stop here"
        s = Recorder.settings[-1]
        assert s.abstain_below_threshold is expected
        assert (s.similarity_threshold, s.cross_lingual_cosine_threshold) == (0.12, 0.57)
        assert s.cross_lingual_mode == variant.cross_lingual_mode


def test_runner_defaults_use_frozen_thresholds_and_explicit_num_ctx(monkeypatch):
    rx = load_script("run_experiments")
    monkeypatch.setattr(sys, "argv", ["run_experiments.py", "--dataset", "d.json", "--pdf-dir", "pdfs"])
    args = rx.parse_args()
    assert (args.threshold, args.cross_lingual_cosine_threshold) == (
        config.CALIBRATED_CE_THRESHOLD, config.CALIBRATED_COSINE_THRESHOLD
    ) == (0.35, 0.55)
    assert args.llm_num_ctx == config.LLM_NUM_CTX == 4096
    assert args.llm_num_predict is None  # answers not capped, as in run final-v1
    assert config.SIMILARITY_THRESHOLD == 0.35  # app default (task prefixes on)


def test_token_usage_is_captured_and_truncation_flagged(pt_collection):
    class CountingChat(RoutingChat):
        def __init__(self, prompt_tokens):
            super().__init__()
            self.prompt_tokens = prompt_tokens

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            yield {"message": {"content": "Resposta [1]."}, "done": False}
            yield {"message": {"content": ""}, "done": True,
                   "prompt_eval_count": self.prompt_tokens, "eval_count": 5}

    for prompt_tokens, truncated in ((1500, False), (4096, True)):
        pipeline = RAGPipeline(pt_collection, reranker_model=MonolingualCrossEncoder(), chat_fn=CountingChat(prompt_tokens))
        result = pipeline.run(PT_TRANSLATION, settings("off"))
        usage = result.to_record()["llm_usage"]
        assert usage == {"prompt_tokens": prompt_tokens, "completion_tokens": 5, "num_ctx": 4096,
                         "possibly_truncated": truncated}


def test_merge_coverage_keeps_judge_settings_of_earlier_runs():
    evaluate_ragas = load_script("evaluate_ragas")
    import math

    previous = {"base": {"valid": 1, "expected": 2, "rate": 0.5, "minutes": 232.4, "judge_num_ctx": 4096}}
    coverages = {
        "base": {"valid": 1, "expected": 2, "rate": 0.5},
        "norerank": {"valid": 4, "expected": 4, "rate": 1.0},
    }
    durations = {"base": math.nan, "norerank": 600.0}
    merged = evaluate_ragas.merge_coverage(previous, coverages, durations, 6144)
    assert merged["base"]["judge_num_ctx"] == 4096 and merged["base"]["minutes"] == 232.4
    assert merged["norerank"]["judge_num_ctx"] == 6144 and merged["norerank"]["minutes"] == 10.0
    # unknown earlier runs stay unknown instead of inheriting the current window
    assert evaluate_ragas.merge_coverage({}, coverages, durations, 6144)["base"]["judge_num_ctx"] is None
