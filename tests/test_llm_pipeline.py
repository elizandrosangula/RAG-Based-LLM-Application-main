import httpx
import ollama
import pytest

from src import config, llm, ollama_manager, vectorstore
from src.pipeline import RAGPipeline, RetrievalSettings, looks_portuguese
from tests.conftest import make_result


class FakeChat:
    def __init__(self, tokens=("Resposta ", "baseada ", "no contexto [1].")):
        self.tokens = tokens
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        for token in self.tokens:
            yield {"message": {"content": token}, "done": False}
        yield {"message": {"content": ""}, "done": True}


# --------------------------------------------------------------------------- #
# Prompt builder / LLM client                                                 #
# --------------------------------------------------------------------------- #
def test_messages_have_single_user_turn_with_context_before_question():
    chunk = vectorstore.RetrievedChunk(
        id="c_page_3_0", text="Document: c_pdf Page: 3 Oracle 8i.", metadata={"source_file": "c_pdf", "page": 3}
    )
    messages = llm.build_messages("Que base de dados?", llm.format_context([chunk]))
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == config.SYSTEM_PROMPT
    user = messages[1]["content"]
    assert user.index("## Context") < user.index("## Question")
    assert "[1] Document: c_pdf | Page: 3\nOracle 8i." in user
    assert "Document: c_pdf Page: 3" not in user  # prefix stripped, shown once as a label


def test_call_llm_streams_with_temperature_option():
    chat = FakeChat()
    answer = "".join(llm.call_llm("ctx", "q", chat_fn=chat))
    assert answer == "Resposta baseada no contexto [1]."
    call = chat.calls[0]
    assert call["stream"] is True
    assert call["options"] == {"temperature": 0.1, "num_ctx": 4096, "num_predict": 1024}
    assert call["model"] == "llama3.2:3b"


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ollama.ResponseError("model 'llama3.2:3b' not found, try pulling it first", 404), "ollama pull llama3.2:3b"),
        (httpx.ConnectError("connection refused"), "not reachable"),
    ],
)
def test_llm_errors_are_user_friendly(error, expected):
    def failing_chat(**kwargs):
        raise error

    with pytest.raises(llm.LLMError, match=expected):
        "".join(llm.call_llm("ctx", "q", chat_fn=failing_chat))


# --------------------------------------------------------------------------- #
# Pipeline                                                                    #
# --------------------------------------------------------------------------- #
PAGES = [
    "• A base de dados do BackOffice é Oracle Enterprise Edition. [REQ072]",
    "• O motor de pesquisa de conteúdos do BackOffice é ElasticSearch. [REQ073]",
    "• O balanceamento de carga usa Apache HTTP Server. [REQ074]",
    "• A gestão documental usa Documentum através de CMIS. [REQ075]",
]


@pytest.fixture
def indexed(collection):
    vectorstore.upsert_document(collection, make_result("caderno.pdf", PAGES))
    return collection


def test_pipeline_run_retrieve_rerank_generate(indexed, fake_cross_encoder):
    chat = FakeChat()
    pipeline = RAGPipeline(indexed, reranker_model=fake_cross_encoder, chat_fn=chat)
    result = pipeline.run("Qual é a base de dados Oracle do BackOffice?", RetrievalSettings(top_k=4, rerank_top_k=2))
    prepared = result.prepared
    assert not prepared.abstained
    assert len(prepared.retrieved) == 4 and len(prepared.context_chunks) == 2
    assert "Oracle" in prepared.context_chunks[0].text
    assert prepared.confidence == "High"
    assert result.answer == "Resposta baseada no contexto [1]."
    assert set(prepared.timings.to_dict()) == {
        "retrieval_ms", "translation_ms", "rerank_ms", "generation_ms", "first_token_ms", "total_s"
    }
    assert prepared.timings.total_s > 0 and prepared.timings.first_token_ms is not None
    record = result.to_record()
    assert record["contexts"][0].startswith("•") and len(record["context_scores"]) == 2


def test_pipeline_abstains_below_threshold_without_calling_llm(indexed, fake_cross_encoder):
    chat = FakeChat()
    pipeline = RAGPipeline(indexed, reranker_model=fake_cross_encoder, chat_fn=chat)
    result = pipeline.run("Qual é a previsão meteorológica para Lisboa amanhã?")
    assert result.prepared.abstained
    assert result.prepared.confidence == "Low"
    assert chat.calls == []
    assert result.answer.startswith("Os documentos fornecidos não contêm")
    assert result.prepared.timings.generation_ms == 0.0


def test_pipeline_without_reranker_sends_top_k_to_llm(indexed):
    chat = FakeChat()
    pipeline = RAGPipeline(indexed, reranker_model=None, chat_fn=chat)
    result = pipeline.run("pesquisa de conteúdos", RetrievalSettings(top_k=3, use_reranker=False))
    assert len(result.prepared.context_chunks) == 3
    assert result.prepared.rerank is None and result.prepared.confidence == "N/A"
    assert len(chat.calls) == 1


def test_pipeline_on_empty_collection(collection, fake_cross_encoder):
    pipeline = RAGPipeline(collection, reranker_model=fake_cross_encoder, chat_fn=FakeChat())
    result = pipeline.run("What is indexed?")
    assert result.prepared.abstained and "knowledge base is empty" in result.answer


def test_standalone_mode_uses_no_context(collection):
    chat = FakeChat()
    result = RAGPipeline(collection, chat_fn=chat).run_standalone("What is the INPI?")
    assert result.prepared.mode == "standalone" and result.prepared.context_chunks == []
    assert chat.calls[0]["messages"][0]["content"] == config.STANDALONE_SYSTEM_PROMPT


@pytest.mark.parametrize(
    "question",
    [
        "Quais são os requisitos de segurança?",
        "Que tecnologia de base de dados usa o BackOffice?",  # no accents
        "O que especifica o [REQ042]?",
        "Como funciona o processo de averbamento",
    ],
)
def test_language_heuristic_portuguese(question):
    assert looks_portuguese(question)


@pytest.mark.parametrize(
    "question",
    [
        "What database technology does the BackOffice use?",
        "What does [REQ042] specify?",
        "How do SLA requirements relate to the monitoring architecture?",
        "Is there no data on this? Do as described.",
    ],
)
def test_language_heuristic_english(question):
    assert not looks_portuguese(question)


# --------------------------------------------------------------------------- #
# Ollama manager                                                              #
# --------------------------------------------------------------------------- #
def test_find_missing_models():
    required = ["llama3.2:3b", "nomic-embed-text:latest"]
    assert ollama_manager.find_missing_models(["llama3.2:3b", "nomic-embed-text"], required) == []
    assert ollama_manager.find_missing_models(["llama3.2:1b"], required) == required


def test_status_when_server_unreachable():
    status = ollama_manager.get_status(base_url="http://127.0.0.1:9", timeout=0.5)
    assert not status.api_available and not status.ready
    assert status.missing_models == list(ollama_manager.REQUIRED_MODELS)


def test_stop_does_nothing_when_app_did_not_start_ollama():
    ollama_manager.stop_started_ollama()  # must not raise nor kill external processes
