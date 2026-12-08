# RAG-Based LLM Application

A fully local Retrieval-Augmented Generation (RAG) prototype for corporate documentation, developed for
the MSc dissertation on hallucination mitigation in a Portuguese public-sector organisation (INPI).

> **Note:** this repository contains the modular, refactored version of the prototype prepared after the MSc
> defence (May 2026). The earlier version, public at the time of the defence, is archived privately and
> available on request.

- **100% local, CPU-only, no external APIs** (RGPD): LLM and embeddings run in [Ollama](https://ollama.com)
  on `localhost`, vectors are stored on disk, ChromaDB telemetry is disabled.
- **Grounded answers**: two-stage retrieval (top-10 cosine → cross-encoder top-3), anti-hallucination
  prompt that refuses when the documents do not contain the answer, citations with document and page, and
  an optional calibrated relevance gate.

| Component | Technology |
|---|---|
| LLM | `llama3.2:3b` via Ollama, `temperature=0.1`, answers capped at 1024 tokens (`num_predict`) |
| Embeddings | `nomic-embed-text:latest` via Ollama (768d), with the `search_document:` / `search_query:` task prefixes |
| Vector store | ChromaDB persistent (`./data-rag-chroma`, HNSW, cosine, `search_ef` 100 / `construction_ef` 200) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local folder `./ms-marco-MiniLM-L-6-v2`) |
| PDF parsing / chunking | PyMuPDF + `RecursiveCharacterTextSplitter` (1500/100) with identifier preservation |
| UI | Streamlit |

## Project structure

```
app.py                  Streamlit UI (C4 L2 "Web Application")
src/
  config.py             Configuration Manager: models, defaults, prompts, normalize_filename()
  ollama_manager.py     Ollama health check (HTTP /api/tags), auto-start, model verification
  ingestion.py          Document Processor: PDF loading, chunking, [REQxxx] preservation, metadata
  vectorstore.py        Vector Store + Embedding Client: idempotent upsert, filters, KB management
  reranker.py           Cross-encoder reranking, sigmoid scores, threshold, confidence
  llm.py                Prompt Builder + LLM Client (streaming, temperature 0.1)
  pipeline.py           RAG Pipeline Orchestrator with per-stage latency
eval/
  dataset_template.json Structure of the 40-question evaluation dataset (6 categories)
  calibrate_thresholds.py  Abstention thresholds from a calibration set (retrieval only)
  run_experiments.py    Experiments E1–E6 of Chapter 6 (answers, contexts, latency, token counts)
  evaluate_ragas.py     RAGAS metrics (faithfulness, answer relevancy, context recall/precision)
  retrieval_diagnostics.py  Recall@k of the stored vector search against exact cosine search
  human_eval.py         Blind human verification of the judge
tests/                  Unit tests (pytest)
test_flow.py            End-to-end smoke test on a temporary vector store
download_rerank.py      Stores the reranker locally for offline use
.streamlit/config.toml  Theme, localhost-only server, no usage statistics
```

## Setup

Requirements: Python 3.12, [Ollama](https://ollama.com/download).

```bash
# 1. Python dependencies
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux/macOS
pip install -r requirements.txt

# 2. Local models (Ollama)
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 3. Reranker stored in ./ms-marco-MiniLM-L-6-v2 (one-time download, then fully offline)
python download_rerank.py
```

## Running the application

```bash
streamlit run app.py
```

The app starts `ollama serve` automatically if no Ollama server is running (and stops it on exit only if
it started it). Everything is served locally (no external fonts, CDNs or scripts: loading the page makes no
external request). `.streamlit/config.toml` binds the server to `localhost`, so the app is not reachable from
the network (this also stops Streamlit from looking up the public IP at startup), and disables usage statistics.

Layout:

- **Header** — system name, INPI identity and status chips (100% local, LLM, documents/chunks). A generic
  emblem and the INPI monogram are drawn inline (SVG/CSS); put a local `assets/inpi_logo.svg` or
  `assets/inpi_logo.png` to show a logo instead.
- **Ask** tab — the question box, clickable example questions from the evaluation corpus (3 PT + 1 EN; shown
  when the knowledge base is not empty), the search settings that differ from the defaults, live progress
  (retrieval → reranking → generation), the answer with its confidence and cross-lingual badges, the source
  cards (document, page, identifiers, relevance) and the timing/token metrics. The examples belong to the
  INPI/IGFEJ case study; edit `EXAMPLE_QUESTIONS` in `app.py` for another corpus. Below the answer:
  - **Copy** (the answer in Markdown) and **Export .md** (question, answer, sources with document, page and
    score, timings and tokens);
  - **View full text of the passages** sent to the LLM;
  - **Session history** — the last 8 answers of the browser session. Each question is answered independently
    (no conversational memory); clicking an entry shows that answer again without calling the LLM.
- **Diagnostics** tab — the query pipeline settings, the top-k vector search (cosine distances, chunks sent
  to the LLM), the cross-encoder scores and logits against the threshold, and the chunks of the last ingestion.
- **Sidebar** — *Knowledge Base* (upload, processing options, **System status**, index warning, indexed
  documents) and *Search* (metadata filters, advanced retrieval options). System status shows the real state
  of the vector store, Ollama and its models, the reranker and the date of the last ingestion.

### Ingesting documents

1. Put your PDFs anywhere (e.g. `knowledge_base/`, which is ignored by git) and upload them in the sidebar.
2. Choose chunk size/overlap (default 1500/100), keep **Preserve identifiers** on, and set the document
   metadata (type, language, version) — it is stored with every chunk and used by the search filters.
3. Click **Process Documents**. Re-processing the same file is idempotent: unchanged files are skipped and
   changed parameters replace the previous chunks (also when the same file is uploaded under another name).
4. Files whose name starts with `RAG` are treated as pre-structured and split on the `$` delimiter.

Use **Indexed documents** in the sidebar to inspect or remove documents, and **Advanced retrieval options**
to change top-k, rerank top-k, the relevance threshold and reranking/abstention.

### Knowledge bases created by an earlier version

The HNSW search parameters are fixed when ChromaDB creates the collection, and vectors computed with and
without the nomic task prefixes must not be mixed. When the vector store is not empty and its collection
lacks `hnsw:search_ef` (or has it below 100), or its chunks were embedded with a different task-prefix
setting, the sidebar shows a warning. In that case use **Indexed documents → Clear knowledge base** (it drops
and recreates the collection with the current parameters) and process the PDFs again.

### Answers, sources and confidence

- The answer is streamed token by token (Markdown, no raw HTML). Markdown images in an answer are shown as
  text, so the browser never fetches an image URL produced by the LLM.
- Answers are capped at 1024 generated tokens (`LLM_NUM_PREDICT` in `src/config.py`; query translations at 128).
  This safeguard was added after the dissertation evaluation run, where one answer fell into a repetition
  loop (4 713 tokens, 444 s); normal answers are far shorter. The evaluation runner keeps no cap by default,
  as in that run (`--llm-num-predict N` sets one).
- **Sources** show document, page, identifiers and the calibrated relevance score
  `sigmoid(cross-encoder logit)` ∈ [0, 1].
- **Confidence** reflects the best supporting chunk: High ≥ 0.75, Medium ≥ 0.45, Low otherwise.
- The prompt instructs the LLM to answer only from the passages and to say when the answer is not in them
  (in the evaluation it refused every out-of-scope question). *Advanced retrieval options → Abstain below
  threshold* (off by default) adds a relevance gate: if the best chunk is below the relevance threshold
  (0.35, calibrated) the system abstains without calling the LLM.
- **Cross-lingual questions** (e.g. English question over Portuguese documents): the cross-encoder is
  English-only and scores such pairs near 0. *Advanced retrieval options → Cross-lingual handling* offers
  `cosine_fallback` (default: select by cosine similarity; with the gate on, threshold 0.55, calibrated),
  `translate` (translate the query locally with the same LLM for retrieval and reranking; the answer stays in
  the user's language) and `off` (strict behaviour of the dissertation baseline).
- A note below the answer tells when it stopped at the 1024-token limit or when the prompt and the answer
  reached the context window (4096 tokens).
- The **Diagnostics** tab shows all top-k retrieved chunks with cosine distances, the reranking scores and the
  chunks produced by the last ingestion.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The unit tests use fake embeddings and a temporary ChromaDB, so they need neither Ollama nor network.

End-to-end smoke test with the real models (temporary vector store, the main knowledge base is untouched):

```bash
python test_flow.py --pdf knowledge_base/my_document.pdf --question "What database does the BackOffice use?"
```

## Evaluation (Chapter 6)

```bash
pip install -r requirements-eval.txt

# 1. Create the dataset from the template (eval/dataset.json is ignored by git),
#    then fill in the 40 questions + ground truths:
#      Windows:      copy eval\dataset_template.json eval\dataset.json
#      Linux/macOS:  cp eval/dataset_template.json eval/dataset.json
#
#    Keep the LLM and the embedding model loaded together (avoids RAM thrashing on CPU machines;
#    the app sets these automatically when it starts Ollama itself):
#      Windows (cmd):  set OLLAMA_MAX_LOADED_MODELS=2   then   set OLLAMA_KEEP_ALIVE=15m
#      Linux/macOS:    export OLLAMA_MAX_LOADED_MODELS=2 OLLAMA_KEEP_ALIVE=15m
ollama serve

# 2a. Calibrate the abstention thresholds (retrieval only, no LLM: a few minutes)
python eval/calibrate_thresholds.py --dataset eval/dataset.json --pdf-dir knowledge_base

# 2b. Run the experiments (answers, contexts, latency) — separate vector store in eval/results/
#     recommended order: E1 E5, then E6, E4, E3, E2 (same --run-id to accumulate)
python eval/run_experiments.py --dataset eval/dataset.json --pdf-dir knowledge_base --experiments E1 E5 --run-id final
#    quick check: --experiments E1 --limit 3

# 3. Compute the RAGAS metrics with a local judge through Ollama.
#    Use a judge outside the LLaMA family: qwen2.5:3b (used for the dissertation evaluation run on CPU,
#    2.5–9.5 h per variant) or qwen2.5:7b if RAM allows. llama3.2:3b often fails to produce parsable verdicts.
#    A 3B judge is noisy: verify it with the human sheet below and rely mainly on context recall /
#    precision, abstention and citation precision. Scores are saved every 5 questions
#    (--checkpoint-every), so re-running the same command after a crash resumes the variant.
#    Raise --num-ctx (6144–8192) for variants with long contexts (E4 without reranking).
ollama pull qwen2.5:3b
python eval/evaluate_ragas.py --run-dir eval/results/<run_id> --judge-model qwen2.5:3b

# 4. Optional: vector search vs. exact search (no judge; added to the report)
python eval/retrieval_diagnostics.py --run-dir eval/results/<run_id> --rerank-check

# Rebuild the report from the saved scores (no judging); pass the judge used, it is shown in the header
python eval/evaluate_ragas.py --run-dir eval/results/<run_id> --judge-model qwen2.5:3b --report-only
```

Blind human verification of the judge (12 stratified questions, scale 0 / 0.5 / 1):

```bash
python eval/human_eval.py prepare --run-dir eval/results/<run_id>     # writes human_eval/sheet_blind.csv|.md + judge_key.csv
# fill human_faithfulness / human_relevancy in sheet_blind.csv (without opening judge_key.csv), then:
python eval/human_eval.py agreement --run-dir eval/results/<run_id>   # Spearman, MAE, mean bias (human − judge)
```

Experiments: E1 baseline, E2 chunk size, E3 top-k, E4 reranking, E5 RAG vs. standalone LLM (as in Chapter 6)
and **E6 retrieval & cross-lingual mitigations** (nomic `search_document:`/`search_query:` task prefixes,
cosine fallback, query translation). E1–E5 keep the dissertation baseline (no prefixes, strict
cross-encoder). Re-running with the same `--run-id` resumes the run and merges `manifest.json`.

The evaluation vector store (`eval/results/chroma-eval`, one collection per chunking/prefix setting) keeps
the HNSW parameters its collections were created with: the dissertation evaluation run used ChromaDB's
default `search_ef = 10`, so its top-k is approximate (quantified by `retrieval_diagnostics.py`). Before a new run,
delete that folder (or pass another `--db-path`) so every variant is indexed with the current parameters.

Outputs are written to `eval/results/<run_id>/` (`manifest.json`, per-variant answers, `latency_summary.md`,
`ragas/summary.md` with one table per experiment). Besides the four RAGAS metrics the report includes the
**OOS abstention accuracy**, the **false abstention rate on in-scope questions** (also by question language),
citation precision, a context-recall lower bound counting judge failures as 0, and the generator prompts
that may have been truncated (prompt plus answer reaching `num_ctx`). It shows `(n=k/N)` when the judge
could not score every question. Outputs contain document excerpts and are not committed.

## Data availability

The case-study documents (INPI/IGFEJ PDFs), the vector store built from them, the evaluation datasets
(40 questions with ground truths, calibration set) and the evaluation outputs (answers, retrieved contexts,
judge scores) are not distributed with this repository, as they contain excerpts of institutional documents.
The repository holds all the code, the tests (fake embeddings and generated text, no documents needed) and
`eval/dataset_template.json`, which documents the dataset structure: copy it to `eval/dataset.json`, write
questions and ground truths for your own PDFs and follow *Evaluation*. The results are reported in Chapter 6
of the dissertation.

## Privacy

Everything runs on the local machine: no external APIs, ChromaDB telemetry off, Streamlit usage statistics
off (`gatherUsageStats = false`) and the server bound to `localhost` (`server.address`). The UI uses system
fonts and inline SVG icons, and Markdown images in answers are shown as text: loading the page makes no
external request.

Never commit documents, the vector store or evaluation outputs: `.gitignore` excludes `*.pdf`,
`data-rag-chroma/`, `eval/results/`, `eval/dataset*.json` (except the template), the local reranker,
`.streamlit/secrets.toml`, `.claude/` and a local logo (`assets/inpi_logo.*`).

## Citation

If you use this code, please cite the dissertation:

> Elizandro Macedo Secretário Sangula. *Retrieval-Augmented Generation for Corporate Knowledge Access: Design,
> Implementation, and Evaluation in the Public Sector*. MSc thesis in Computer Science and Engineering,
> Instituto Superior Técnico, Universidade de Lisboa, May 2026.

```bibtex
@mastersthesis{sangula2026rag,
  author = {Elizandro Macedo Secret{\'a}rio Sangula},
  title  = {Retrieval-Augmented Generation for Corporate Knowledge Access: Design, Implementation,
            and Evaluation in the Public Sector},
  school = {Instituto Superior T{\'e}cnico, Universidade de Lisboa},
  type   = {{MSc} thesis in Computer Science and Engineering},
  year   = {2026},
  month  = may
}
```

## License

MIT — see [LICENSE](LICENSE).
