# Kavita's RAG learning guide

## Start with the problem
A general-purpose LLM may not know a private document, and retraining it every time a document changes is expensive. Retrieval-augmented generation (RAG) searches the document corpus at question time and passes a limited set of relevant excerpts to the generator. Retrieval quality and generation quality are separate problems.

## Follow the code, one stage at a time

| Concept | What / why in this project | Alternative and trade-off | Read |
| --- | --- | --- | --- |
| Extraction | PDF pages, DOCX paragraphs and TXT line blocks preserve evidence location. OCR is for image-only PDFs. | PyMuPDF, Docling, Unstructured; more layout capabilities, different dependencies and resource cost. | ingestion.py |
| Chunking | Break long text into overlapping windows, so search retrieves focused context. Prefer sentence and word boundaries; fixed windows are a comparison baseline. | Token-based, recursive separator, semantic or parent-child chunking. Token-based limits match encoder budgets; semantic methods cost more. | chunking.py |
| Embeddings | A pretrained MiniLM bi-encoder maps passages and queries independently into a shared vector space. Normalized vectors enable cosine similarity by dot product. | E5, BGE, multilingual models, domain-trained embeddings. Compare retrieval performance, dimension, speed and memory on the same dataset. | models.py |
| FAISS | IndexFlatIP is exact inner-product search; normalized embeddings make it equivalent to cosine ranking. Simple and suitable for the project size. | NumPy brute force, HNSW / IVF for larger indexes, Qdrant or Chroma for richer persistence and filtering. Approximate search trades accuracy for speed. | models.py |
| BM25 | Keyword search weights rare terms more heavily, saturates term frequency and accounts for text length. Good for IDs, numbers and specific names. | TF-IDF, Elasticsearch, OpenSearch. BM25 can miss synonyms. | lexical.py |
| Hybrid retrieval | BM25 catches exact terms; vectors catch semantic similarity. RRF combines ranking positions instead of adding incompatible raw scores. | Weighted score fusion after normalization; learned rank fusion. | retrieval.py |
| Cross-encoder | Reads question and candidate text together to score each relationship. Usually more expensive than independent embeddings; use after retrieval, not across the entire corpus. | Reranking with a smaller/larger model or LLM; trade latency, RAM, accuracy. | models.py, retrieval.py |
| Prompt & LLM | Ollama sends selected evidence to a downloaded local model; instruct it to use only evidence and cite a numbered source. | llama.cpp, other local inference runtimes, paid hosted models. The project intentionally avoids cloud inference. | generation.py |
| Citations | Stable file and location metadata lets the user inspect the source. Numeric citation validation checks source IDs, not factual entailment. | Exact quoted spans and entailment checks; more complex but potentially stronger. | types.py, generation.py |
| Abstention | Empty retrieval returns an explicit no-evidence message; unavailable model or invalid citations triggers labeled extractive fallback. | Calibrated thresholds, relevance classifier, NLI verification. Current lexical matches can still retrieve irrelevant text. | generation.py |
| Persistence | Store corpus JSON and vector arrays locally; invalidate cache when corpus changes. | SQLite + vector database, metadata tables, incremental indexes. | store.py, models.py |
| API & UI | Separate backend and Streamlit frontend; API validation and loopback-only access. | Flask, Django, Gradio, React. FastAPI has typed input validation; Streamlit makes data apps simple. | api.py, app.py |
| Evaluation | Use labeled question/evidence pairs; compare identical questions, top K and chunk settings; report skips honestly. | RAGAS, DeepEval, BEIR-style benchmark, human review. Frameworks cannot replace valid ground truth. | evaluation.py |

## The essential mathematics

- **Cosine similarity:** dot(q, d) / (norm(q) * norm(d)). Normalize both vectors once and use inner product. Higher values indicate greater angular similarity, not correctness probability.
- **BM25:** sum of inverse-document-frequency weights times a saturating term-frequency factor, adjusted for document length. Read lexical.py and calculate a three-document example by hand.
- **RRF:** for each candidate, sum 1 / (60 + rank) across available ranked lists. If a chunk ranks 1st in keyword and 2nd in vector search, its score is 1/61 + 1/62. A chunk missing from one list has no contribution from that list.
- **Precision@K:** number of relevant unique evidence units within K / K.
- **Recall@K:** number of relevant units found / total labeled relevant units.
- **MRR@K:** average reciprocal rank of the first relevant unit, zero when none appears in K.

## Learning sequence and practical exercises

1. Run keyword mode without a model. Upload two sample files. Inspect extraction metadata; manually trace question to source.
2. Print fixed chunks with sizes 300 and 800, observe overlap and boundaries. Change overlap and compare the benchmark.
3. Run real semantic mode; inspect shape of embeddings and normalized vector dot products. Ask a paraphrased question.
4. Test a keyword query with a rare code and a paraphrase with the same meaning; record BM25 and FAISS rankings.
5. Calculate RRF for the returned ranks, then compare actual hybrid mode.
6. Enable reranking and inspect candidate ordering; compare MRR and latency with hybrid mode. Do not assume it is always better.
7. Enable Ollama. Ask a known question, then an unsupported question. Inspect whether each statement is justified by cited evidence.
8. Run evaluation locally; interpret misses, abstentions and latency. Fill the generated human_review.csv manually, including correctness and faithfulness.
9. Make one new labeled corpus with different topics to reduce overfitting to the sample.
10. Add a test and attempt an improvement (token chunking, multilingual retrieval, incremental index), measure before-and-after on a held-out set.

## Interview questions to answer using your own experiments

- Why RAG instead of fine-tuning? How do you separate retrieval failures from generation failures?
- Why normalize before IndexFlatIP? Why use exact search here? When would HNSW or IVF make sense?
- BM25 vs semantic search: what happens with a product code, synonym, or numeric question?
- Why RRF instead of summing BM25 and cosine values?
- Why rerank only a candidate pool? What is the latency trade-off?
- How do chunk size, overlap, top K and context window affect recall and cost?
- What is the difference between Precision@K, Recall@K and MRR? Why evaluate answerable and unanswerable questions separately?
- What is answer correctness vs faithfulness? Why does a valid citation ID not guarantee a true answer?
- What happens if an index returns -1, if the source PDF is scanned, or if Ollama is offline?
- Why cache embeddings? How does changing the document corpus invalidate the cache?
- How would you protect private data, handle malicious document instructions, and evolve to a production service?

For each question, explain the choice, show the relevant implementation, and use a measured example. The point of this version is understanding the pipeline, not memorizing a long technology list.
