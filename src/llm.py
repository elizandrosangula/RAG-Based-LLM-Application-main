"""Prompt construction and LLM generation (dissertation Sections 4.5 stages 4-5 and 5.3.3).

C4 L3 components "Prompt Builder" and "LLM Client".

- One system message with the anti-hallucination rules (Table 4.8).
- One user message containing the numbered context passages (with document
  name and page, for citation) followed by the question.
- Local streaming generation with ``llama3.2:3b`` at ``temperature=0.1``.
"""

from __future__ import annotations

from typing import Any, Callable, Iterator, Sequence

import httpx
import ollama

from src import config
from src.vectorstore import RetrievedChunk


class LLMError(RuntimeError):
    """User-facing error raised when the local LLM cannot produce an answer."""


# --------------------------------------------------------------------------- #
# Prompt builder                                                              #
# --------------------------------------------------------------------------- #
def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Number each passage and label it with its document name (as shown in the UI) and page."""
    blocks = [
        f"[{n}] Document: {chunk.metadata.get('file_name') or chunk.source_file} | Page: {chunk.page}\n"
        f"{chunk.clean_text.strip()}"
        for n, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n---\n\n".join(blocks)


def build_translation_messages(question: str, target_language: str) -> list[dict[str, str]]:
    language = "European Portuguese" if target_language == "pt" else "English"
    return [
        {
            "role": "system",
            "content": (
                f"You translate search queries into {language}. Keep identifiers such as [REQ042] or ENT01, "
                "product names and acronyms unchanged. Output only the translated query, without quotes, "
                "notes or explanations."
            ),
        },
        {"role": "user", "content": question.strip()},
    ]


def translate_query(
    question: str,
    target_language: str,
    model: str = config.LLM_MODEL,
    chat_fn: Callable[..., Any] | None = None,
    num_ctx: int = config.LLM_NUM_CTX,
) -> str:
    """Translate a query locally (same LLM, temperature 0.0, short output cap) for cross-lingual retrieval."""
    messages = build_translation_messages(question, target_language)
    raw = "".join(stream_chat(messages, model, 0.0, chat_fn, num_ctx, num_predict=config.TRANSLATION_NUM_PREDICT))
    first_line = next((line for line in raw.strip().splitlines() if line.strip()), "")
    return first_line.strip().strip('"“”«»\'').strip()


ANSWER_LANGUAGE_INSTRUCTIONS = {
    "en": "Answer directly in the first sentence. Write the answer in English, even if the context is in Portuguese.",
    "pt": (
        "Responde diretamente na primeira frase. "
        "Escreve a resposta em português europeu, mesmo que o contexto esteja em inglês."
    ),
}


def build_user_message(question: str, context: str, answer_language: str | None = None) -> str:
    """Context first, then the question. ``answer_language`` ("pt"/"en") makes the reply
    language explicit: with context in another language, small models otherwise tend to
    answer in the language of the context (RNF-10)."""
    instruction = "Answer using only the context above, citing the passages you used."
    if answer_language in ANSWER_LANGUAGE_INSTRUCTIONS:
        instruction += " " + ANSWER_LANGUAGE_INSTRUCTIONS[answer_language]
    return (
        "## Context\n"
        f"{context.strip() or '(no context passages were retrieved)'}\n\n"
        "## Question\n"
        f"{question.strip()}\n\n"
        f"{instruction}"
    )


def build_messages(question: str, context: str, answer_language: str | None = None) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": config.SYSTEM_PROMPT},
        {"role": "user", "content": build_user_message(question, context, answer_language)},
    ]


def build_standalone_messages(question: str) -> list[dict[str, str]]:
    """Messages for experiment E5 (standalone LLM without retrieval)."""
    return [
        {"role": "system", "content": config.STANDALONE_SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]


# --------------------------------------------------------------------------- #
# LLM client                                                                  #
# --------------------------------------------------------------------------- #
_client: ollama.Client | None = None


def get_client() -> ollama.Client:
    global _client
    if _client is None:
        _client = ollama.Client(host=config.OLLAMA_BASE_URL, timeout=config.OLLAMA_TIMEOUT_S * 5)
    return _client


def _field(obj: Any, key: str) -> Any:
    """Read a field from an ollama response (dict in ollama<0.4, object afterwards)."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _friendly_error(exc: Exception, model: str) -> str:
    status = getattr(exc, "status_code", None)
    message = str(getattr(exc, "error", "") or exc)
    if status == 404 or "not found" in message.lower():
        return f"The model '{model}' is not installed in Ollama. Run: ollama pull {model}"
    if isinstance(exc, (httpx.ConnectError, ConnectionError)) or "connect" in message.lower():
        return (
            f"The local Ollama server is not reachable at {config.OLLAMA_BASE_URL}. "
            "Start it with 'ollama serve' (or restart the app) and try again."
        )
    if isinstance(exc, httpx.TimeoutException):
        return "The local LLM did not answer in time. The machine may be overloaded; please retry."
    return f"The local LLM failed to generate an answer: {message}"


def possibly_truncated(prompt_tokens: int | None, completion_tokens: int | None, num_ctx: int | None) -> bool:
    """True when the prompt plus the answer reached the context window.

    Ollama then drops tokens: it truncates a prompt that fills the window, and a
    long answer triggers a context shift that discards earlier tokens mid-answer,
    so the model may not have seen the whole prompt while answering.
    """
    if not prompt_tokens or not num_ctx:
        return False
    return prompt_tokens >= num_ctx - 8 or prompt_tokens + (completion_tokens or 0) >= num_ctx


def stream_chat(
    messages: list[dict[str, str]],
    model: str = config.LLM_MODEL,
    temperature: float = config.LLM_TEMPERATURE,
    chat_fn: Callable[..., Any] | None = None,
    num_ctx: int = config.LLM_NUM_CTX,
    usage: dict[str, Any] | None = None,
    num_predict: int | None = config.LLM_NUM_PREDICT,
) -> Iterator[str]:
    """Stream the answer tokens from Ollama. Raises :class:`LLMError` on failure.

    ``num_predict`` caps the number of generated tokens (``None`` = no cap): a
    safeguard against repetition loops.

    ``usage`` (optional dict) receives the token counts reported by Ollama in
    the final chunk: ``prompt_tokens`` (prompt_eval_count), ``completion_tokens``
    (eval_count), ``num_ctx`` and ``possibly_truncated`` (prompt plus answer reached
    the window, see :func:`possibly_truncated`).
    """
    chat = chat_fn or get_client().chat
    options: dict[str, Any] = {"temperature": temperature, "num_ctx": num_ctx}
    if num_predict is not None:
        options["num_predict"] = num_predict
    try:
        response = chat(model=model, messages=messages, stream=True, options=options)
        for chunk in response:
            message = _field(chunk, "message")
            content = _field(message, "content") if message is not None else None
            if content:
                yield content
            if _field(chunk, "done"):
                if usage is not None:
                    prompt_tokens = _field(chunk, "prompt_eval_count")
                    completion_tokens = _field(chunk, "eval_count")
                    usage.update(
                        {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "num_ctx": num_ctx,
                            "possibly_truncated": possibly_truncated(prompt_tokens, completion_tokens, num_ctx),
                        }
                    )
                break
    except LLMError:
        raise
    except Exception as exc:  # noqa: BLE001 - mapped to a user-facing message
        raise LLMError(_friendly_error(exc, model)) from exc


def call_llm(
    context: str,
    question: str,
    model: str = config.LLM_MODEL,
    temperature: float = config.LLM_TEMPERATURE,
    chat_fn: Callable[..., Any] | None = None,
    num_ctx: int = config.LLM_NUM_CTX,
) -> Iterator[str]:
    """Context-constrained, streaming generation (Section 5.3.3)."""
    return stream_chat(build_messages(question, context), model, temperature, chat_fn, num_ctx)
