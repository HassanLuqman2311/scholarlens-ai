import os
import re
import csv
from typing import List, Dict, Any, Optional
from pypdf import PdfReader

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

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


class SimpleRecursiveSplitter:
    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 150):
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_size must be positive and chunk_overlap must be between 0 and chunk_size")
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
                if break_point > start + self.chunk_overlap:
                    end = break_point + 1
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            # Always advance, even when a nearby separator creates a short chunk.
            start = max(start + 1, end - self.chunk_overlap) if end < text_len else text_len
        return chunks


class MultiDocumentProcessor:
    """
    Universal Multi-Format Ingestion Engine.
    Supports: .pdf, .docx, .txt, .md, and .csv with exact section / page / row metadata.
    """

    def __init__(self, chunk_size: int = 700, chunk_overlap: int = 150, ocr_reader=None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Optional injection point for deterministic OCR tests; normal use loads Paddle lazily.
        self.ocr_reader = ocr_reader
        self.last_ocr_info: Dict[str, Any] = {"enabled": False, "pages_attempted": 0, "pages_recognized": 0, "skipped_pages": 0, "errors": []}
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
        elif ext == ".docx":
            return self.extract_from_docx(file_path, doc_label)
        elif ext in [".txt", ".md"]:
            return self.extract_from_text(file_path, doc_label)
        elif ext == ".csv":
            return self.extract_from_csv(file_path, doc_label)
        else:
            raise ValueError(f"Unsupported file type: {ext or '(no extension)'}")

    def extract_from_pdf(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        label = doc_label or os.path.basename(file_path)
        self.last_ocr_info = {
            "enabled": False, "candidate_pages": 0, "pages_attempted": 0,
            "pages_recognized": 0, "skipped_pages": 0,
            "pages_skipped_by_limit": 0, "errors": []
        }
        page_texts: List[str] = []

        # Keep native PDF text extraction as the fast, high-fidelity default.
        try:
            if pdfplumber is None:
                raise ImportError("pdfplumber is unavailable; using pypdf fallback")
            with pdfplumber.open(file_path) as pdf:
                page_texts = [self.clean_text(page.extract_text() or "") for page in pdf.pages]
        except Exception:
            reader = PdfReader(file_path)
            page_texts = [self.clean_text(page.extract_text() or "") for page in reader.pages]

        # Run OCR only on image-based or nearly empty pages. A normal text page
        # never initializes PaddleOCR, downloads models, or pays OCR latency.
        candidate_pages = [idx for idx, text in enumerate(page_texts) if len(text) < 30]
        self.last_ocr_info["candidate_pages"] = len(candidate_pages)
        self.last_ocr_info["skipped_pages"] = len(page_texts) - len(candidate_pages)
        try:
            max_ocr_pages = max(0, int(os.getenv("SCHOLARLENS_MAX_OCR_PAGES_PER_PDF", "12")))
        except (TypeError, ValueError):
            max_ocr_pages = 12
        selected_pages = candidate_pages[:max_ocr_pages]
        self.last_ocr_info["pages_skipped_by_limit"] = len(candidate_pages) - len(selected_pages)

        if selected_pages:
            try:
                if self.ocr_reader is not None:
                    read_page = self.ocr_reader
                else:
                    from src.paddle_ocr import get_ocr_pipeline, recognize_pdf_page
                    # Fail once before iterating pages when the optional runtime is absent,
                    # and initialize/cache model weights only once per process.
                    get_ocr_pipeline()
                    read_page = lambda path, page_idx: recognize_pdf_page(path, page_idx)
                for idx in selected_pages:
                    self.last_ocr_info["pages_attempted"] += 1
                    try:
                        ocr_text = self.clean_text(read_page(file_path, idx))
                        self.last_ocr_info["enabled"] = True
                        if ocr_text:
                            native_text = page_texts[idx]
                            # Preserve short native headers/footers without duplication.
                            if native_text and native_text.casefold() not in ocr_text.casefold():
                                page_texts[idx] = self.clean_text(native_text + "\n" + ocr_text)
                            else:
                                page_texts[idx] = ocr_text
                            self.last_ocr_info["pages_recognized"] += 1
                    except Exception as exc:
                        self.last_ocr_info["errors"].append(f"Page {idx + 1}: {type(exc).__name__}: {exc}")
            except ImportError as exc:
                self.last_ocr_info["errors"].append(str(exc))
            except Exception as exc:
                self.last_ocr_info["errors"].append(f"OCR setup failed: {type(exc).__name__}: {exc}")

        pages: List[Dict[str, Any]] = []
        for idx, clean in enumerate(page_texts):
            if clean:
                pages.append({
                    "doc_name": label,
                    "doc_label": label,
                    "page": idx + 1,
                    "source_location": f"Page {idx + 1}",
                    "text": clean,
                    "char_count": len(clean)
                })
        return pages

    def extract_from_docx(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        label = doc_label or os.path.basename(file_path)
        pages: List[Dict[str, Any]] = []

        if not HAS_DOCX:
            raise ImportError("python-docx is required to read .docx files")

        doc = DocxDocument(file_path)
        full_text = []
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                paragraph = Paragraph(child, doc)
                if paragraph.text.strip():
                    full_text.append(paragraph.text.strip())
            elif isinstance(child, CT_Tbl):
                block = Table(child, doc)
                for row in block.rows:
                    cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if cells:
                        full_text.append(" | ".join(cells))

        joined = "\n\n".join(full_text)
        words = joined.split()
        block_size = 500
        for i in range(0, len(words), block_size):
            chunk_words = words[i:i + block_size]
            clean = " ".join(chunk_words)
            pages.append({
                "doc_name": label,
                "doc_label": label,
                "page": (i // block_size) + 1,
                "source_location": f"Block {(i // block_size) + 1}",
                "text": clean,
                "char_count": len(clean)
            })
        return pages

    def extract_from_text(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        label = doc_label or os.path.basename(file_path)
        pages: List[Dict[str, Any]] = []

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        clean = self.clean_text(content)
        lines = clean.split("\n\n")
        current_page_lines = []
        page_idx = 1
        current_len = 0

        for line in lines:
            current_page_lines.append(line)
            current_len += len(line)
            if current_len >= 1800:
                pages.append({
                    "doc_name": label,
                    "doc_label": label,
                    "page": page_idx,
                    "source_location": f"Section {page_idx}",
                    "text": "\n\n".join(current_page_lines),
                    "char_count": current_len
                })
                page_idx += 1
                current_page_lines = []
                current_len = 0

        if current_page_lines:
            pages.append({
                "doc_name": label,
                "doc_label": label,
                "page": page_idx,
                "source_location": f"Section {page_idx}",
                "text": "\n\n".join(current_page_lines),
                "char_count": current_len
            })
        return pages

    def extract_from_csv(self, file_path: str, doc_label: Optional[str] = None) -> List[Dict[str, Any]]:
        """Converts tabular CSV rows into semantic key-value text blocks."""
        label = doc_label or os.path.basename(file_path)
        pages: List[Dict[str, Any]] = []

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            rows = list(reader)

        batch_size = 20
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            row_texts = []
            for r_idx, row in enumerate(batch):
                row_str = " | ".join([f"{k}: {v}" for k, v in row.items() if v])
                row_texts.append(f"Row {i + r_idx + 1}: {row_str}")

            clean = "\n".join(row_texts)
            start_row = i + 1
            end_row = i + len(batch)
            pages.append({
                "doc_name": label,
                "doc_label": label,
                "page": (i // batch_size) + 1,
                "source_location": f"Rows {start_row}-{end_row}",
                "text": f"Table: {label} (Headers: {', '.join(headers)})\n\n{clean}",
                "char_count": len(clean)
            })
        return pages

    def process_multiple_files(self, file_paths: List[str], doc_labels: Optional[List[str]] = None):
        """Unified multi-format batch processor with explicit provenance labeling."""
        all_pages: List[Dict[str, Any]] = []
        doc_registry: Dict[str, Dict[str, Any]] = {}

        label_counts: Dict[str, int] = {}
        used_labels = set()
        for idx, p in enumerate(file_paths):
            original_label = doc_labels[idx] if doc_labels and idx < len(doc_labels) else os.path.basename(p)
            label_counts[original_label] = label_counts.get(original_label, 0) + 1
            occurrence = label_counts[original_label]
            stem, ext = os.path.splitext(original_label)
            label = original_label if occurrence == 1 else f"{stem} ({occurrence}){ext}"
            while label in used_labels:
                occurrence += 1
                label_counts[original_label] = occurrence
                label = f"{stem} ({occurrence}){ext}"
            used_labels.add(label)
            doc_pages = self.extract_from_file(p, doc_label=label)
            fname = label
            doc_registry[fname] = {
                "pages": len(doc_pages),
                "total_chars": sum(pg["char_count"] for pg in doc_pages),
                "format": os.path.splitext(label)[1].upper(),
                "source_unit": {".pdf": "pages", ".docx": "blocks", ".txt": "sections", ".md": "sections", ".csv": "row groups"}.get(os.path.splitext(label)[1].lower(), "source units"),
                "file_path": p
            }
            if os.path.splitext(label)[1].lower() == ".pdf":
                doc_registry[fname]["ocr"] = dict(self.last_ocr_info)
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
                    "source_location": pg.get("source_location", f"Page {pg['page']}"),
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
