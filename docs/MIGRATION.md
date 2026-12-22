# From v1 to v2

The original implementation remains in legacy/. The original main-file name now launches the new Streamlit app (which requires the local backend). The v2 upgrade was reviewed through pull request #1 and merged into the main branch. The exact v1 source remains available in the legacy directory and Git history.

| Previous implementation | Upgrade |
| --- | --- |
| Single script | Modular services, records, API, UI, tests |
| PDF only | PDF, DOCX, TXT, optional OCR |
| Fixed 500-character chunks, overlap 100 | Configurable fixed or boundary-aware chunks, stable source metadata |
| IndexFlatL2 semantic retrieval, Top 3 | Normalized vector search with IndexFlatIP, adjustable top K, BM25, RRF and cross-encoder |
| Index built on upload in memory | Locally persisted corpus and vector cache |
| Possible -1 returned by FAISS accepted as Python negative index | Reject index values outside 0..length-1 |
| Ollama response without source enforcement or timeout | Loopback URL, bounded context, timeout, cited source IDs, labeled fallback |
| No explicit metrics | Labeled dataset, strategy comparison, timings and human review |
| Single UI | Local REST API, Streamlit and CLI |

The code deliberately stays lightweight and framework-transparent: retrieval is implemented in Python rather than hidden behind a large orchestration library. SQLite, production auth, larger-scale indexes, token-aware chunks, stronger prompt-injection defense and held-out evaluation are logical later extensions. Do not migrate private data into Git; upload locally again.
