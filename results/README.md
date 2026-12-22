# Evaluation results

The committed reports describe experiments that actually ran; they are not targets or invented performance claims.

| File | Contents |
| --- | --- |
| [benchmark.json](benchmark.json) | Run metadata, configuration, completed/skipped modes and aggregate scores |
| [benchmark_summary.csv](benchmark_summary.csv) | Comparable completed-run metrics |
| [question_metrics.csv](question_metrics.csv) | Per-question gold evidence, retrieved evidence and metrics |
| [chunking/](chunking/) | Fixed and boundary-aware chunking comparisons |
| [test-results.txt](test-results.txt) | Automated test output |

**Baseline:** 50 fictional questions (40 answerable and 10 unanswerable). Actual BM25 Precision@4 = 0.275, Recall@4 = 0.85, MRR@4 = 0.8333. This is a small sample corpus, not general model accuracy.

Semantic, hybrid, reranked and real Ollama experiments were not completed in the development environment. See [validation](../docs/VALIDATION.md). The generated human-review CSV is ignored by Git because it can contain private excerpts and answers if run on a personal corpus.

From the repository root, with dependencies installed:

```bash
python -m rag.evaluation --modes keyword semantic hybrid reranked --chunking
python -m rag.evaluation --modes keyword semantic hybrid reranked --llm --judge
```

Use separate output directories when comparing experiments. Report the configuration, question count, abstention and missing-model skips alongside metrics. See [evaluation guide](../docs/EVALUATION.md) for definitions.
