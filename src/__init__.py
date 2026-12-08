"""RAG application package.

Module layout mirrors the C4 Level 3 "API Server" components of the
dissertation (Table 4.6):

- ``config``          -> Configuration Manager
- ``ollama_manager``  -> Ollama lifecycle management (Section 5.1.1)
- ``ingestion``       -> Document Processor
- ``vectorstore``     -> Vector Store Client + Embedding Client
- ``reranker``        -> Cross-encoder reranking (Section 5.3.2)
- ``llm``             -> Prompt Builder + LLM Client
- ``pipeline``        -> RAG Pipeline Orchestrator
"""
