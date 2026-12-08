"""Streamlit UI (AppTest): tabs, example pills, answer notes, copy/export, history and the index warning.

The app runs against a temporary ChromaDB with fake embeddings, a fake
cross-encoder and a scripted LLM: no Ollama, no network, no model download.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.runtime.media_file_storage import MediaFileKind
from streamlit.runtime.memory_media_file_storage import MemoryMediaFileStorage
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import ButtonGroup

from src import config, llm, ollama_manager, reranker, vectorstore
from tests.conftest import FakeCrossEncoder, FakeEmbeddingFunction, make_result

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REQ083 = "Que metodologia de gestão de projeto é imposta pelo requisito [REQ083]?"
CMIS = "Que protocolo é usado pela gestão documental?"
ANSWER = "A metodologia exigida é PRINCE2 [1]."
PAGES = [
    "• A metodologia de gestão de projeto imposta ao PROJETO é PRINCE2. [REQ083]",
    "• O motor de pesquisa de conteúdos do BackOffice é o ElasticSearch. [REQ073]",
    "• A gestão documental usa o protocolo CMIS. [REQ075]",
]


class AppEmbedder(FakeEmbeddingFunction):
    """Stands in for OllamaEmbeddingClient (same constructor and methods)."""

    def __init__(self, *args, **kwargs):
        self.use_task_prefixes = config.USE_TASK_PREFIXES

    def embed_documents(self, texts):
        return self(texts)

    def embed_query(self, text):
        return self([text])[0]


class ScriptedChat:
    """Streams the next scripted reply (the last one is repeated); a list reply is streamed token by token."""

    def __init__(self):
        self.calls = []
        self.replies = [ANSWER]
        self.prompt_tokens, self.completion_tokens = 900, 40

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        for token in [reply] if isinstance(reply, str) else reply:
            yield {"message": {"content": token}, "done": False}
        yield {"message": {"content": ""}, "done": True,
               "prompt_eval_count": self.prompt_tokens, "eval_count": self.completion_tokens}


def pill_indices(self) -> list[int]:
    """AppTest 1.40 expects a list value (st.feedback); single-select st.pills holds one value or None."""
    value = self.value
    values = [] if value is None else value if isinstance(value, list) else [value]
    return [self.options.index(self.format_func(v)) for v in values]


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    monkeypatch.setattr(ButtonGroup, "indices", property(pill_indices))
    st.cache_resource.clear()
    st.cache_data.clear()
    monkeypatch.setattr(config, "VECTOR_DB_PATH", tmp_path / "db")
    monkeypatch.setattr(config, "AUTO_START_OLLAMA", False)
    status = ollama_manager.OllamaStatus(
        api_available=True, process_running=True, models=[config.LLM_MODEL, config.EMBEDDING_MODEL]
    )
    monkeypatch.setattr(ollama_manager, "get_status", lambda: status)
    monkeypatch.setattr(vectorstore, "OllamaEmbeddingClient", AppEmbedder)
    monkeypatch.setattr(reranker, "load_cross_encoder", lambda: FakeCrossEncoder())
    chat = ScriptedChat()
    monkeypatch.setattr(llm, "get_client", lambda: SimpleNamespace(chat=chat))
    yield SimpleNamespace(db=tmp_path / "db", chat=chat)
    st.cache_resource.clear()


def index_pages(db: Path, pages: list[str] = PAGES) -> None:
    collection = vectorstore.get_collection(vectorstore.get_client(db), embedding_function=AppEmbedder())
    vectorstore.upsert_document(collection, make_result("input.pdf", pages), embedder=AppEmbedder())


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def markdown_text(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def ask(at: AppTest, question: str) -> AppTest:
    at.text_input(key="question_input").set_value(question)
    next(b for b in at.button if b.label.startswith("Ask")).click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def expander(at: AppTest, prefix: str):
    return next(e for e in at.expander if e.label.startswith(prefix))


def test_layout_has_ask_and_diagnostics_tabs_examples_and_guidance(app_env):
    index_pages(app_env.db)
    at = run_app()
    assert [t.label for t in at.tabs] == ["Ask", "Diagnostics"]
    assert [b.label for b in at.button if b.label.startswith("Ask")] == ["Ask"]
    [pills] = at.button_group
    assert [o.content for o in pills.options] == [
        "PT · Metodologia exigida no [REQ083]",
        "PT · Domínios tecnológicos do IGFEJ",
        "PT · Protocolo da gestão documental",
        "EN · ESB for external systems",
    ]
    text = markdown_text(at)
    assert "RAG System for INPI" in text and "1 docs · 3 chunks" in text
    assert "How it works" in text
    assert not at.sidebar.warning
    assert "Ask a question" in at.tabs[1].info[0].value
    assert app_env.chat.calls == []


def test_examples_are_hidden_while_the_knowledge_base_is_empty(app_env):
    at = run_app()
    assert not at.button_group
    assert "knowledge base is empty" in at.info[0].value
    assert "Knowledge base empty" in markdown_text(at)


def test_example_pill_asks_once_and_renders_answer_sources_and_metrics(app_env):
    index_pages(app_env.db)
    at = run_app()
    at.button_group[0].set_value([REQ083]).run()
    assert not at.exception, [e.value for e in at.exception]

    assert len(app_env.chat.calls) == 1  # one LLM call: the pill does not trigger a rerun loop
    assert at.text_input(key="question_input").value == REQ083
    assert at.session_state["example_pill"] is None  # cleared so it can be clicked again
    text = markdown_text(at)
    assert "PRINCE2" in text
    assert "Confidence: High" in text
    assert 'class="src-card"' in text and "REQ083" in text
    assert "Total time" in text and "900 / 40" in text
    assert "safety limit" not in text and "context window" not in text
    assert at.status[0].label.startswith("Answer ready")

    diagnostics = at.tabs[1]
    summary = next(m.value for m in diagnostics.markdown if "kv-grid" in m.value)
    assert summary.count('class="kv"') == 6 and "wide" not in summary  # symmetric 3 x 2 grid
    assert len(diagnostics.dataframe) == 2  # vector search + reranking
    assert "Score (sigmoid)" in diagnostics.dataframe[1].value.columns

    at.run()  # a plain rerun shows the stored answer without asking again
    assert len(app_env.chat.calls) == 1 and "PRINCE2" in markdown_text(at)


def test_answer_notes_for_the_token_cap_and_the_context_window(app_env):
    index_pages(app_env.db)
    app_env.chat.prompt_tokens, app_env.chat.completion_tokens = 3500, config.LLM_NUM_PREDICT
    at = ask(run_app(), REQ083)
    assert not at.exception, [e.value for e in at.exception]
    assert app_env.chat.calls[0]["options"]["num_predict"] == config.LLM_NUM_PREDICT
    text = markdown_text(at)
    assert f"Response stopped at the {config.LLM_NUM_PREDICT}-token safety limit." in text
    assert "context window (4096 tokens)" in text


def test_index_problems_warning_is_shown_in_the_sidebar(app_env):
    legacy = vectorstore.get_client(app_env.db).create_collection(  # earlier version: default search_ef
        config.COLLECTION_NAME, embedding_function=AppEmbedder(), metadata={"hnsw:space": "cosine"}
    )
    vectorstore.upsert_document(legacy, make_result("input.pdf", PAGES), embedder=AppEmbedder())
    at = run_app()
    [warning] = at.sidebar.warning
    assert "The knowledge base must be rebuilt" in warning.value
    assert "search_ef" in warning.value


def test_changed_search_settings_are_listed_under_the_question_box(app_env):
    index_pages(app_env.db)
    at = run_app()
    assert "Active settings" not in markdown_text(at)  # defaults: no chips
    next(s for s in at.sidebar.selectbox if s.label == "Cross-lingual handling").set_value("translate")
    language = at.sidebar.selectbox(key="filter_language")
    language.set_value(language.options[1]).run()
    assert not at.exception, [e.value for e in at.exception]
    text = markdown_text(at)
    assert "Active settings" in text and "Mode: translate" in text and "Filters: 1 active" in text


def test_answer_can_be_copied_and_exported_as_markdown(app_env, monkeypatch):
    downloads = []
    load = MemoryMediaFileStorage.load_and_get_id

    def spy(self, path_or_data, mimetype, kind, filename=None):
        if kind == MediaFileKind.DOWNLOADABLE:
            downloads.append((path_or_data, mimetype, filename))
        return load(self, path_or_data, mimetype, kind, filename)

    monkeypatch.setattr(MemoryMediaFileStorage, "load_and_get_id", spy)
    index_pages(app_env.db)
    at = ask(run_app(), REQ083)

    [code] = at.code  # inside the Copy popover; st.code has its own copy-to-clipboard button
    assert code.value == ANSWER and code.language == "markdown"
    [button] = at.get("download_button")
    assert button.proto.label == "Export .md"
    data, mime, file_name = downloads[-1]
    report = data.decode("utf-8")
    assert mime == "text/markdown" and file_name.startswith("rag-answer-") and file_name.endswith(".md")
    assert f"## Question\n\n{REQ083}\n" in report and f"## Answer\n\n{ANSWER}\n" in report
    assert "| 1 | input.pdf | " in report and "(relevance) |" in report
    assert "- Tokens: 900 prompt / 40 answer" in report
    assert PAGES[0][2:] not in report  # sources are listed by document, page and score, not by their text


def test_session_history_restores_a_previous_answer_without_calling_the_llm(app_env):
    index_pages(app_env.db)
    cmis_answer = "A gestão documental usa o protocolo CMIS [1]."
    app_env.chat.replies = [ANSWER, cmis_answer]
    at = ask(ask(run_app(), REQ083), CMIS)
    assert len(app_env.chat.calls) == 2 and cmis_answer in markdown_text(at)

    history = expander(at, "Session history")
    assert history.label == "Session history (2)"
    newest, oldest = history.button
    assert CMIS in newest.label and REQ083 in oldest.label
    assert newest.disabled and not oldest.disabled  # the answer on screen cannot be selected again

    oldest.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(app_env.chat.calls) == 2  # restored from the session: no new LLM call
    text = markdown_text(at)
    assert ANSWER in text and cmis_answer not in text
    assert at.text_input(key="question_input").value == REQ083
    assert [b.disabled for b in expander(at, "Session history").button] == [False, True]
    assert REQ083 in next(m.value for m in at.tabs[1].markdown if "diag-question" in m.value)


def test_full_text_of_the_passages_is_escaped_and_keeps_line_breaks(app_env):
    index_pages(app_env.db, [PAGES[0] + "\nFases: <início> & <fecho>.", *PAGES[1:]])
    at = ask(run_app(), REQ083)
    passages = expander(at, "View full text of the")
    assert passages.label == "View full text of the 3 passages"
    [content] = [m.value for m in passages.markdown]
    assert content.count('class="passage"') == 3 and "\n" not in content  # a single line of HTML
    assert "PRINCE2. [REQ083]<br>Fases: &lt;início&gt; &amp; &lt;fecho&gt;." in content
    assert "<início>" not in content


def test_markdown_images_in_the_answer_are_shown_as_text(app_env):
    """An image in an LLM answer would make the browser fetch its URL: it is escaped, also across tokens."""
    index_pages(app_env.db)
    app_env.chat.replies = [
        ["A metodologia é PRINCE2 [1]. !", "[logo](http://example.com/a.png) e ![b](http://example.com/b.png)"]
    ]
    at = ask(run_app(), REQ083)

    def body() -> str:
        return next(m.value for m in at.tabs[0].markdown if "PRINCE2 [1]" in m.value)

    assert "![" not in body() and body().count("!\[") == 2  # streamed answer
    at.run()
    assert "![" not in body() and body().count("!\[") == 2  # answer rendered again from the session
    assert "![" not in at.code[0].value  # Copy shows the same neutralised text
