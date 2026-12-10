import os
import re
import csv
from typing import List, Dict, Any, Optional, Tuple
import pdfplumber
from pypdf import PdfReader

try:
    from docx import Document as DocxDocument
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


# Characters Windows does not allow in file names, plus control characters.
_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_upload_name(name: str) -> str:
    """Reduces an uploaded file's name to a safe bare file name (no directories)."""
    base = os.path.basename(name.replace("\\", "/"))
    base = _UNSAFE_FILENAME_CHARS.sub("_", base).strip(" .")
    return base or "document"


def stage_uploads(uploads: List[Tuple[str, bytes]], dest_dir: str) -> List[str]:
    """
    Writes uploaded files into dest_dir under their original names, so that citations,
    chunk ids and the document filter show 'paper.pdf' rather than a temp-file name.
    Names that collide (case-insensitively, as on Windows) get ' (2)', ' (3)', ...
    Returns the written paths in upload order.
    """
    paths: List[str] = []
    used = set()
    for name, data in uploads:
        clean = safe_upload_name(name)
        stem, ext = os.path.splitext(clean)
        candidate, n = clean, 2
        while candidate.lower() in used:
            candidate = f"{stem} ({n}){ext}"
            n += 1
        used.add(candidate.lower())
        path = os.path.join(dest_dir, candidate)
        with open(path, "wb") as f:
            f.write(data)
        paths.append(path)
    return paths


class SimpleRecursiveSplitter:
    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> List[str]:
        if not text:
            return []
        chunks = []
        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            if end < text_len:
                break_point = max(
                    text.rfind("\n\n", start, end),
                    text.rfind(". ", start, end),
                    text.rfind("\n", start, end),
                    text.rfind(" ", start, end)
                )
                if break_point > start + 100:
                    end = break_point + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start = end - self.chunk_overlap if end < text_len else text_len
        return chunks


class MultiDocumentProcessor:
    """
    Universal Multi-Format Ingestion Engine.
    Supports: .pdf, .docx, .txt, .md, and .csv with exact section / page / row metadata.
    """

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        if HAS_LANGCHAIN:
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", ". ", " ", ""],
                keep_separator=True
            )
        else:
            self.splitter = SimpleRecursiveSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )

    def clean_text(self, text: str) -> str:
        if not text:
            return ""
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ ]{2,}", " ", text)
        return text.strip()

    def extract_from_file(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        """Auto-detects format from extension and routes to specialized parser."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            return self.extract_from_pdf(file_path, doc_label)
        elif ext in [".docx", ".doc"]:
            return self.extract_from_docx(file_path, doc_label)
        elif ext in [".txt", ".md"]:
            return self.extract_from_text(file_path, doc_label)
        elif ext == ".csv":
            return self.extract_from_csv(file_path, doc_label)
        else:
            # Fallback text reading
            return self.extract_from_text(file_path, doc_label)

    def extract_from_pdf(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        filename = os.path.basename(file_path)
        label = doc_label or filename
        pages: List[Dict[str, Any]] = []

        try:
            with pdfplumber.open(file_path) as pdf:
                for idx, page in enumerate(pdf.pages):
                    raw = page.extract_text() or ""
                    clean = self.clean_text(raw)
                    if clean:
                        pages.append({
                            "doc_name": filename,
                            "doc_label": label,
                            "page": idx + 1,
                            "text": clean,
                            "char_count": len(clean)
                        })
        except Exception:
            pages.clear()
            reader = PdfReader(file_path)
            for idx, page in enumerate(reader.pages):
                raw = page.extract_text() or ""
                clean = self.clean_text(raw)
                if clean:
                    pages.append({
                        "doc_name": filename,
                        "doc_label": label,
                        "page": idx + 1,
                        "text": clean,
                        "char_count": len(clean)
                    })
        return pages

    def extract_from_docx(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        filename = os.path.basename(file_path)
        label = doc_label or filename
        pages: List[Dict[str, Any]] = []

        if not HAS_DOCX:
            return self.extract_from_text(file_path, doc_label)

        doc = DocxDocument(file_path)
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())

        joined = "\n\n".join(full_text)
        # Approximate 500 words per page
        words = joined.split()
        page_size = 500
        for i in range(0, max(1, len(words)), page_size):
            chunk_words = words[i:i + page_size]
            clean = " ".join(chunk_words)
            pages.append({
                "doc_name": filename,
                "doc_label": label,
                "page": (i // page_size) + 1,
                "text": clean,
                "char_count": len(clean)
            })
        return pages

    def extract_from_text(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        filename = os.path.basename(file_path)
        label = doc_label or filename
        pages: List[Dict[str, Any]] = []

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        clean = self.clean_text(content)
        # Chunk into pseudo-pages for citation attribution
        lines = clean.split("\n\n")
        current_page_lines = []
        page_idx = 1
        current_len = 0

        for line in lines:
            current_page_lines.append(line)
            current_len += len(line)
            if current_len >= 1800:
                pages.append({
                    "doc_name": filename,
                    "doc_label": label,
                    "page": page_idx,
                    "text": "\n\n".join(current_page_lines),
                    "char_count": current_len
                })
                page_idx += 1
                current_page_lines = []
                current_len = 0

        if current_page_lines:
            pages.append({
                "doc_name": filename,
                "doc_label": label,
                "page": page_idx,
                "text": "\n\n".join(current_page_lines),
                "char_count": current_len
            })
        return pages

    def extract_from_csv(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        """Converts tabular CSV rows into semantic key-value text blocks."""
        filename = os.path.basename(file_path)
        label = doc_label or filename
        pages: List[Dict[str, Any]] = []

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            rows = list(reader)

        # Batch 20 rows per section/page
        batch_size = 20
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            row_texts = []
            for r_idx, row in enumerate(batch):
                row_str = " | ".join([f"{k}: {v}" for k, v in row.items() if v])
                row_texts.append(f"Row {i + r_idx + 1}: {row_str}")

            clean = "\n".join(row_texts)
            pages.append({
                "doc_name": filename,
                "doc_label": label,
                "page": (i // batch_size) + 1,
                "text": f"Table: {filename} (Headers: {', '.join(headers)})\n\n{clean}",
                "char_count": len(clean)
            })
        return pages

    def process_multiple_files(self, file_paths: List[str]):
        """Unified multi-format batch processor."""
        all_pages: List[Dict[str, Any]] = []
        doc_registry: Dict[str, Dict[str, Any]] = {}

        for p in file_paths:
            doc_pages = self.extract_from_file(p)
            fname = os.path.basename(p)
            doc_registry[fname] = {
                "pages": len(doc_pages),
                "total_chars": sum(pg["char_count"] for pg in doc_pages),
                "format": os.path.splitext(p)[1].upper(),
                "file_path": p
            }
            all_pages.extend(doc_pages)

        corpus_chunks: List[Dict[str, Any]] = []
        global_id = 0

        for pg in all_pages:
            sub_chunks = self.splitter.split_text(pg["text"])
            for sub_idx, chunk_txt in enumerate(sub_chunks):
                if len(chunk_txt.strip()) < 25:
                    continue

                chunk_entry = {
                    "chunk_id": f"{pg['doc_name']}_p{pg['page']}_c{sub_idx}",
                    "text": chunk_txt.strip(),
                    "doc_name": pg["doc_name"],
                    "doc_label": pg["doc_label"],
                    "page": pg["page"],
                    "sub_idx": sub_idx,
                    "global_id": global_id,
                    "char_length": len(chunk_txt.strip())
                }
                corpus_chunks.append(chunk_entry)
                global_id += 1

        return corpus_chunks, doc_registry

    # Backwards compatibility alias
    def process_multiple_pdfs(self, file_paths: List[str]):
        return self.process_multiple_files(file_paths)
