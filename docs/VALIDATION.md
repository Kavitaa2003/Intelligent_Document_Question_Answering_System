# Validation report

Development test date: 22 December 2026. The baseline and tests were executed locally in the development environment. No deployment was performed.

- 26 automated tests passed (see results/test-results.txt).
- Real PDF and DOCX extraction, English OCR with installed Tesseract, local corpus operations, FastAPI request/response tests, lexical retrieval, NumPy exact cosine search, vector cache, citation validation, metric calculations and fallback behavior were exercised.
- Semantic and reranking pipeline logic used deterministic test doubles, not downloaded neural weights.
- Real BM25 benchmark on 50 fictional labeled questions: precision@4 0.275, recall@4 0.85, MRR@4 0.8333, key-phrase coverage 0.7292, unanswerable abstention 0.70, answerable abstention 0.05. See results/benchmark.json and question_metrics.csv.
- Fixed vs boundary-aware chunking was benchmarked in keyword mode at multiple sizes. The small sample gave similar retrieval scores, with slightly lower MRR for 300-character fixed chunks. No claim of improvement for hybrid or reranking yet.
- Missing real model dependencies/weights prevented actual semantic, hybrid, neural reranker and FAISS executions. Ollama and the Streamlit UI were not run in this environment. The Windows batch files were not exercised on Windows. Model smoke checks and full evaluation must run on the target machine before claiming completed end-to-end AI validation.

The code is implemented, but the real model and frontend validation checklist remains: install dependencies, run tests, start backend and UI, try each retrieval mode, run scripts.smoke_models with and without --llm, and run the full benchmark. Verify output modes and vector backend; no numerical result is invented for missing models.
