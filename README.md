# Intelligent Document Question Answering System
### Hybrid RAG · Neural Reranking · AI Evaluation

A local, single-user document question answering project by Kavita Anil Shewale. This version extends the original Streamlit + PyPDF2 + Sentence Transformers + FAISS + Ollama prototype into a modular retrieval and evaluation application. It is designed for learning and AI engineer / GenAI intern portfolio demonstrations, not production deployment.

## What it does

1. Upload PDF, DOCX or TXT documents; optionally OCR scanned PDF pages.
2. Extract text with page, paragraph or line-range metadata and store it locally.
3. Split text using configurable fixed windows or sentence/word boundary-aware (recursive-style) windows.
4. Retrieve evidence via BM25, semantic FAISS search, hybrid reciprocal rank fusion, or hybrid cross-encoder reranking.
5. Generate a citation-bearing answer with a downloaded Ollama model, or return explicitly labeled extractive evidence without an LLM.
6. Inspect retrieved excerpts, rank scores, source locations, latency and evaluation metrics.

No hosting, API keys, cloud database or paid LLM API is required. First-time dependency and model downloads need internet. Inference uses CPU and local Ollama at 127.0.0.1. Uploaded extracted text and vectors remain in the local data directory. This is not an authenticated or encrypted multi-user service.

## Quick start on Windows

Install 64-bit Python 3.12, Git (optional if downloading ZIP), and optionally Ollama and Tesseract. Use Python 3.12 for dependency compatibility. In a terminal at the project root:

    setup.bat

This installs the full dependencies in a virtual environment. If installing PyTorch is too large, or the machine has limited RAM, start with `setup_core.bat` instead and use the API/CLI. Full dependency installation and real model execution must be checked on the target laptop.

In two separate terminal windows:

    start_backend.bat
    start_ui.bat

Open **http://127.0.0.1:8501**. Backend docs: http://127.0.0.1:8000/docs. The Swagger interface may need internet for its CDN assets.

For a first run:
- Choose Document library, upload any of the fictional sample TXT files.
- Choose Ask documents and BM25 mode with the LLM unchecked.
- Ask a question, inspect evidence, then repeat using Semantic, Hybrid and Reranked.
- The first semantic or reranker call downloads a small pretrained model. Wait for it to finish. If memory is tight, use keyword mode or only semantic mode.
- Enable local Ollama generation only after you have a model installed. In a terminal:

      ollama pull llama3

  The original Llama 3 default may be too large for an 8 GB laptop. A smaller alternative to try is `ollama pull qwen2.5:1.5b` and change `LLM_MODEL=qwen2.5:1.5b` and `JUDGE_MODEL=qwen2.5:1.5b` in .env. Actual memory and speed depend on hardware and model. Restart the backend after editing .env.
- For offline-only model loading after initial download, set `OFFLINE_MODELS=1`.
- Optional OCR: install Tesseract and set TESSERACT_CMD in .env. OCR is English-oriented by default.

### Manual commands instead of batch files

    py -3.12 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
    .venv\Scripts\python.exe -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
    .venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false

### Lightweight offline terminal mode
After setup_core.bat, use an activated environment:

    .venv\Scripts\activate.bat
    python -m rag.cli add samples/refund_policy.txt
    python -m rag.cli list
    python -m rag.cli ask "What is the refund policy?" --mode keyword

Use the actual sample filenames shown in samples/. CLI and API share a local library; do not run them simultaneously against the same data directory.

## Repository structure

The source code, interface, evaluation artifacts and documentation are separated so each part can be understood and tested independently.

```text
Intelligent_Document_Question_Answering_System/
├── rag/                         # Core RAG package
│   ├── __init__.py
│   ├── api.py                   # FastAPI endpoints
│   ├── cli.py                   # Lightweight terminal interface
│   ├── config.py                # Local settings and resource limits
│   ├── types.py                 # Document, chunk and retrieval records
│   ├── ingestion.py             # Document loading and optional OCR
│   ├── chunking.py              # Fixed and boundary-aware chunking
│   ├── lexical.py               # BM25 keyword retrieval
│   ├── models.py                # Embeddings, FAISS and reranker adapters
│   ├── retrieval.py             # Semantic/hybrid retrieval and rank fusion
│   ├── generation.py            # Ollama and extractive fallback
│   ├── service.py               # Pipeline orchestration
│   ├── store.py                 # Local persistence
│   └── evaluation.py            # Retrieval and answer evaluation
├── datasets/
│   └── questions.json           # 50 labeled evaluation questions
├── samples/                     # Fictional sample documents
├── tests/
│   └── test_rag.py              # Unit and integration tests
├── results/                     # Measured baseline reports
│   ├── benchmark.json
│   ├── benchmark_summary.csv
│   ├── question_metrics.csv
│   ├── test-results.txt
│   └── chunking/                # Chunking comparison reports
├── docs/                        # Learning, migration and validation guides
├── scripts/                     # Dataset setup and real-model smoke checks
├── legacy/                      # Original v1 source retained for reference
├── app.py                       # Streamlit frontend
├── Marvellous_Intelligent_Document_Question_Answering_System.py
│                                # Backward-compatible frontend entry point
├── requirements.txt             # Full AI and UI dependencies
├── requirements-core.txt        # Lightweight core dependencies
├── requirements-dev.txt         # Test dependencies
├── .env.example                # Configuration template
├── .gitignore                  # Excludes private/runtime files
├── setup.bat                   # Full Windows setup
├── setup_core.bat              # Lightweight Windows setup
├── start_backend.bat           # Local API
├── start_ui.bat                # Local frontend
├── test.bat                    # Run automated tests
└── README.md
```

The local `data/`, `.venv/` and `.env` are generated or created on the user's computer and excluded from version control. Model weights are downloaded separately; no private documents or credentials should be committed.

**Start exploring:** [Core package](rag/) · [Sample documents](samples/) · [Tests](tests/) · [Evaluation results](results/) · [Learning guide](docs/LEARNING_GUIDE.md) · [Scripts](scripts/)

## Architecture

```mermaid
flowchart LR
  U[Streamlit] --> A[FastAPI]
  A --> SVC[RAG Service]
  CLI[Local CLI] --> SVC
  E[Evaluation runner] --> SVC
  SVC --> I[Ingestion and source metadata]
  I --> C[Chunking]
  C --> B[BM25]
  C --> V[Sentence Transformer and FAISS]
  B --> F[Reciprocal rank fusion]
  V --> F
  F --> R[Optional Cross-Encoder]
  B --> G[Local Ollama or extractive fallback]
  V --> G
  F --> G
  R --> G
  G --> S[Answer and citations]
  SVC <--> P[Local document and vector storage]
```

| File | Responsibility |
| --- | --- |
| app.py | Streamlit UI |
| rag/api.py | REST API, validation and upload |
| rag/service.py | Pipeline orchestration and index reuse |
| rag/ingestion.py | PDF, DOCX, TXT, optional OCR |
| rag/chunking.py | Chunk windows, overlap, stable identifiers |
| rag/lexical.py | BM25 inverted index |
| rag/models.py | Embeddings, vector cache, FAISS and cross-encoder |
| rag/retrieval.py | Retrieval modes and RRF |
| rag/generation.py | Ollama prompts, source IDs, extractive answer |
| rag/store.py | JSON corpus and local storage |
| rag/evaluation.py | Labeled experiments and metrics |
| datasets/questions.json | 50 fictional evaluation questions |
| samples/ | Fictional source documents |
| tests/test_rag.py | Automated tests |
| legacy/ | Original v1 implementation retained |

## Evaluation and validation

    python -m unittest discover -s tests -v
    python -m pytest -q
    python -m rag.evaluation --modes keyword semantic hybrid reranked --chunking
    python -m rag.evaluation --modes keyword semantic hybrid reranked --llm --judge
    python -m scripts.smoke_models --llm

Measured development-environment baseline: 50 labeled questions (40 answerable, 10 unanswerable), BM25 Precision@4 = 0.275, Recall@4 = 0.85, MRR@4 = 0.8333; unanswerable abstention = 0.70. This small fictional corpus is not a general industry benchmark. Model-assisted comparison, real FAISS and Ollama generation are not yet measured because the actual ML dependencies/model weights were unavailable in the test environment. Tests of retrieval wiring use explicitly injected doubles. Read [Validation](docs/VALIDATION.md) for the exact boundary of verification. Do not claim performance improvements until the model experiments run.

For the learning path see [Learning guide](docs/LEARNING_GUIDE.md), [Evaluation guide](docs/EVALUATION.md), [Migration](docs/MIGRATION.md), and [how to read the results](results/README.md).

## Limitations

Character-based chunking may truncate a long sentence or exceed the embedding model's token limit. BM25, cosine threshold, reranking and citation formatting are heuristics, not calibrated confidence or proof of faithfulness. OCR and document extraction may miss tables or complex layouts. Citations point to source units, not exact bounding boxes. Local corpus is intentionally small; JSON storage and exhaustive FAISS search favor clarity. Generation is bounded by a local timeout; prompts and validation cannot eliminate hallucination or prompt injection. No production auth, authorization, audit trail, deployment or concurrency guarantee.
