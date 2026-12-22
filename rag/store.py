"""Private, single-user local corpus. Persist extracted text, not original binaries."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from .types import Document, Unit
from .config import MAX_FILES, MAX_TOTAL_CHARS

def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        name = Path(stream.name)
        json.dump(data,stream,ensure_ascii=False,indent=2)
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)

class Corpus:
    def __init__(self, directory):
        self.path = Path(directory)/"documents.json"
        self.documents = {}
        if self.path.exists():
            for row in json.loads(self.path.read_text(encoding="utf-8")):
                self.documents[row["id"]] = Document(row["id"],row["filename"],tuple(Unit(**u) for u in row["units"]),row["size"])

    def save(self):
        atomic_json(self.path,[d.as_dict() for d in self.documents.values()])

    def add(self, document):
        if document.id in self.documents:
            raise ValueError("An identical file already exists.")
        if any(d.filename == document.filename for d in self.documents.values()):
            raise ValueError("A document with this name exists. Rename or remove it first.")
        if len(self.documents) >= MAX_FILES or sum(len(u.text) for d in [*self.documents.values(),document] for u in d.units) > MAX_TOTAL_CHARS:
            raise ValueError("Local library capacity reached.")
        self.documents[document.id] = document
        try:
            self.save()
        except Exception:
            del self.documents[document.id]
            raise

    def remove(self, document_id):
        document = self.documents.pop(document_id)
        try:
            self.save()
        except Exception:
            self.documents[document_id] = document
            raise

    def scoped(self, ids=None):
        if ids:
            missing = set(ids)-self.documents.keys()
            if missing:
                raise KeyError("Unknown document ID")
            return [d for id_,d in self.documents.items() if id_ in ids]
        return list(self.documents.values())
