"""Character windows: original-style fixed, or boundary-aware recursive splitting.

Chunks never cross a source unit; page-level citations remain valid.
"""
import hashlib
import re
from .types import Chunk, RetrievalConfig
from .config import MAX_CHUNKS

def chunk_documents(documents, config: RetrievalConfig):
    result = []
    for document in documents:
        for unit in document.units:
            text = re.sub(r"\s+", " ", unit.text).strip()
            start = 0
            while start < len(text):
                end = min(start + config.chunk_size, len(text))
                if config.strategy == "recursive" and end < len(text):
                    # Prioritize a sentence boundary; otherwise fall back to a word boundary.
                    lower = start + config.chunk_size // 2
                    candidates = [text.rfind(sep, lower, end) for sep in (". ", "? ", "! ")]
                    boundary = max(candidates)
                    if boundary >= lower:
                        end = boundary + 1
                    else:
                        boundary = text.rfind(" ", lower, end)
                        if boundary >= lower:
                            end = boundary
                content = text[start:end].strip()
                if content:
                    key = f"{document.id}|{unit.location}|{start}|{end}|{content}"
                    result.append(Chunk(hashlib.sha256(key.encode()).hexdigest(), document.id, document.filename, unit.location, start, end, content))
                    if len(result) > MAX_CHUNKS:
                        raise ValueError("Index exceeds the 5000-chunk limit. Remove documents or increase chunk size.")
                if end >= len(text):
                    break
                start = max(start+1, end - config.overlap)
    return result
