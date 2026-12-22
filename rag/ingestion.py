"""Extract text with stable source locations. No user-supplied code is executed."""
import hashlib
import io
import shutil
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from pypdf import PdfReader
from docx import Document as WordDocument
import pypdfium2 as pdfium
from .config import MAX_BYTES, MAX_PAGES, MAX_CHARS
from .types import Document, Unit

class DocumentError(ValueError):
    pass

def ocr_page(raw, number, command):
    executable = shutil.which(command) or (command if Path(command).is_file() else None)
    if not executable:
        raise DocumentError("Scanned page needs Tesseract. Install it and set TESSERACT_CMD in .env.")
    try:
        with pdfium.PdfDocument(raw) as pdf:
            page = pdf[number]
            try:
                if max(page.get_size()) > 2000:
                    raise DocumentError("Scanned page is too large to render.")
                bitmap = page.render(scale=2)
                try:
                    with TemporaryDirectory() as directory:
                        image = Path(directory) / "page.png"
                        bitmap.to_pil().save(image)
                        result = subprocess.run([executable, str(image), "stdout", "-l", "eng"],
                                                capture_output=True, check=True, timeout=45)
                        return result.stdout.decode("utf-8", errors="replace")
                finally:
                    bitmap.close()
            finally:
                page.close()
    except (OSError, subprocess.SubprocessError) as exc:
        raise DocumentError("OCR failed; check Tesseract and English language data.") from exc

def load_document(filename: str, raw: bytes, enable_ocr=False, tesseract_cmd="tesseract") -> Document:
    name = Path(filename.replace("\\", "/")).name
    ext = Path(name).suffix.lower()
    if not name or len(name) > 180 or ext not in {".pdf", ".docx", ".txt"}:
        raise DocumentError("Use a PDF, DOCX or UTF-8 TXT file.")
    if not 0 < len(raw) <= MAX_BYTES:
        raise DocumentError("File must be non-empty and no larger than 20 MB.")
    units = []
    try:
        if ext == ".pdf":
            if not raw.startswith(b"%PDF"):
                raise DocumentError("Invalid PDF header.")
            pdf = PdfReader(io.BytesIO(raw))
            if pdf.is_encrypted or len(pdf.pages) > MAX_PAGES:
                raise DocumentError("PDF must be unencrypted and contain no more than 100 pages.")
            scanned = 0
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if len(text.strip()) < 20 and enable_ocr:
                    scanned += 1
                    if scanned > 15:
                        raise DocumentError("Split scanned PDFs into files with no more than 15 scanned pages.")
                    text = ocr_page(raw, i, tesseract_cmd)
                if text.strip():
                    units.append(Unit(f"Page {i+1}", text))
        elif ext == ".docx":
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if len(archive.infolist()) > 3000 or sum(x.file_size for x in archive.infolist()) > 50*1024*1024:
                    raise DocumentError("DOCX archive is too large.")
                if "word/document.xml" not in archive.namelist():
                    raise DocumentError("Invalid DOCX archive.")
            word = WordDocument(io.BytesIO(raw))
            units = [Unit(f"Paragraph {i+1}", p.text) for i,p in enumerate(word.paragraphs) if p.text.strip()]
            for i,table in enumerate(word.tables):
                text = "\n".join(" | ".join(cell.text for cell in row.cells) for row in table.rows)
                if text.strip():
                    units.append(Unit(f"Table {i+1}", text))
        else:
            text = raw.decode("utf-8-sig")
            if "\x00" in text:
                raise DocumentError("TXT must be plain UTF-8 text.")
            lines = text.splitlines()
            units = [Unit(f"Lines {i+1}-{min(i+20,len(lines))}", "\n".join(lines[i:i+20])) for i in range(0,len(lines),20) if "\n".join(lines[i:i+20]).strip()]
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError("Unable to parse this document. Verify its format and encoding.") from exc
    if not units:
        raise DocumentError("No readable text found. Enable OCR for scanned PDFs.")
    if sum(len(u.text) for u in units) > MAX_CHARS:
        raise DocumentError("Extracted text exceeds 250,000 characters; split the document.")
    # Use filename in ID to distinguish two intentionally named copies if hashes differ.
    return Document(hashlib.sha256(raw).hexdigest(), name, tuple(units), len(raw))
