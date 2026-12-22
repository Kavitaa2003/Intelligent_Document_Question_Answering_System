# Utility scripts

These scripts support the learning and validation workflow. Run them from the repository root using the configured Python virtual environment.

| Script | Purpose |
| --- | --- |
| [create_dataset.py](create_dataset.py) | Rebuilds the bundled fictional question/evidence dataset |
| [smoke_models.py](smoke_models.py) | Checks actual Sentence Transformer embeddings, FAISS and cross-encoder reranking; optional Ollama generation |

```bash
python -m scripts.create_dataset
python -m scripts.smoke_models
python -m scripts.smoke_models --llm
```

The smoke checks require real downloaded model weights. A missing model or FAISS must be treated as a validation failure, not a successful end-to-end test. The root-level Windows batch files remain the stable application entry points: setup.bat, setup_core.bat, start_backend.bat, start_ui.bat and test.bat.
