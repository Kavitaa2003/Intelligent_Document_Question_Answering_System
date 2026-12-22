# Reproducible evaluation

The bundled dataset contains 50 manually labeled fictional questions: 40 answerable and 10 unanswerable. It covers direct, paraphrased, numerical and multi-evidence questions. Labels refer to unique filename plus page/paragraph/line-range rather than chunk ID, permitting comparisons across chunking methods.

Run from an activated environment:
- Baseline: `python -m rag.evaluation --modes keyword`
- Retrieval: `python -m rag.evaluation --modes keyword semantic hybrid reranked`
- Chunking: `python -m rag.evaluation --modes keyword --chunking --output results/chunking`
- Full generation: `python -m rag.evaluation --modes keyword semantic hybrid reranked --llm --judge`

The evaluator creates a separate temporary corpus, so sample testing does not pollute the user library. A missing embedding/reranker is reported as skipped rather than silently measuring the fallback. Generation fallback is counted. Reports contain per-question evidence, answer, retrieval and generation timings, and summary metrics. The checked-in baseline is compact; run the commands to regenerate full benchmark.json and human_review.csv.

Precision@K divides by K even when fewer unique source units are retrieved. Recall@K divides by the count of gold evidence units. MRR is the mean reciprocal rank of the first gold item. Unanswerable queries are excluded from retrieval averages and scored separately for abstention. Key-phrase coverage is a literal matching proxy, not exact correctness. Judge faithfulness is the fraction of extracted claims the local judge considers supported, not independent human truth. Judge failure or no judge produces null. Record human correctness (0/1) and claim support (0..1) with notes in the review CSV, and compare against judge outcomes. Report the number of pairs actually judged.

Compare runs with the same models, dataset, top K and hardware. Use a held-out corpus before claiming general improvements. First-retrieval timing includes initialization; mean warm retrieval excludes the first question. Timing is hardware-dependent. Extractive answers are selected matching sentences, not always correct answers.
