import io
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
from backend.app.core.chunking import PageText, TextChunk, chunk_pages
from backend.app.utils.exceptions import DocumentProcessingError
from backend.app.utils.helpers import clean_text, compute_sha256
from backend.app.utils.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx", ".pptx", ".xlsx"}
ZIP_OFFICE_EXTENSIONS = {".docx", ".pptx", ".xlsx"}


@dataclass
class ExtractionOutcome:
    pages: List[PageText]
    full_text: str
    doc_hash: str
    safe_filename: str
    file_type: str
    ocr_used: bool = False


def sanitize_filename(filename: str) -> str:
    base = (filename or "upload.txt").replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip()
    return cleaned or "upload.txt"


def _extract_docx_zip_fallback(file_bytes: bytes) -> str:
    """Pure-Python OOXML extractor extracting both paragraphs and table cells from .docx."""
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise DocumentProcessingError("Invalid DOCX archive: missing word/document.xml.")
        root = ET.fromstring(zf.read("word/document.xml"))
        blocks: List[str] = []
        # Extract paragraphs & tables cleanly in document order
        ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        for elem in root.iter():
            if elem.tag == f"{ns_w}p":
                texts = [t.text for t in elem.iter(f"{ns_w}t") if t.text]
                line = "".join(texts).strip()
                if line:
                    blocks.append(line)
            elif elem.tag == f"{ns_w}tr":
                row_cells: List[str] = []
                for tc in elem.findall(f".//{ns_w}tc"):
                    cell_txt = "".join(t.text for t in tc.iter(f"{ns_w}t") if t.text).strip()
                    if cell_txt:
                        row_cells.append(cell_txt)
                if row_cells:
                    blocks.append(" | ".join(row_cells))
        return clean_text("\n".join(blocks))


def _extract_xlsx_zip_fallback(file_bytes: bytes) -> List[PageText]:
    """Pure-Python OOXML spreadsheet extractor reading sharedStrings and worksheet cells."""
    pages: List[PageText] = []
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root:
                txt = "".join(el.text for el in si.iter() if el.tag.endswith("}t") and el.text)
                shared_strings.append(txt)

        sheet_names = sorted(
            [n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")],
            key=lambda s: int("".join(ch for ch in Path(s).stem if ch.isdigit()) or "0"),
        )
        if not sheet_names:
            raise DocumentProcessingError("Invalid XLSX archive: no worksheets found.")

        for idx, sname in enumerate(sheet_names, start=1):
            root = ET.fromstring(zf.read(sname))
            rows_out: List[str] = []
            for row in root.iter():
                if not row.tag.endswith("}row"):
                    continue
                vals: List[str] = []
                for cell in row:
                    if not cell.tag.endswith("}c"):
                        continue
                    cell_type = cell.attrib.get("t", "")
                    val_text = ""
                    for child in cell:
                        if child.tag.endswith("}v") and child.text is not None:
                            raw_v = child.text
                            if cell_type == "s" and raw_v.isdigit() and int(raw_v) < len(shared_strings):
                                val_text = shared_strings[int(raw_v)]
                            else:
                                val_text = raw_v
                        elif child.tag.endswith("}is"):
                            val_text = "".join(t.text for t in child.iter() if t.tag.endswith("}t") and t.text)
                    if val_text.strip():
                        vals.append(val_text.strip())
                if vals:
                    rows_out.append(" | ".join(vals))
            cleaned = clean_text(f"Sheet {idx}\n" + "\n".join(rows_out))
            if rows_out and cleaned:
                pages.append(PageText(page_number=idx, text=cleaned))
    return pages


def _extract_pdf_text_fallback(file_bytes: bytes) -> List[PageText]:
    """Minimal fallback parser for uncompressed literal PDF text streams when pypdf is absent."""
    raw_latin = file_bytes.decode("latin-1", errors="ignore")
    chunks: List[str] = []
    for m in re.finditer(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", raw_latin):
        chunks.append(m.group(1).replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\"))
    for m in re.finditer(r"\[(.*?)\]\s*TJ", raw_latin, flags=re.DOTALL):
        inner = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", m.group(1))
        if inner:
            chunks.append("".join(inner))
    cleaned = clean_text(" ".join(chunks))
    return [PageText(page_number=1, text=cleaned)] if cleaned else []


def _try_ocr_pdf(file_bytes: bytes) -> Tuple[List[PageText], bool]:
    try:
        from pdf2image import convert_from_bytes
        import pytesseract
    except ImportError:
        logger.info("OCR packages (pdf2image / pytesseract) unavailable; skipping PDF OCR.")
        return [], False

    try:
        images = convert_from_bytes(file_bytes)
        pages: List[PageText] = []
        for idx, img in enumerate(images, start=1):
            txt = clean_text(pytesseract.image_to_string(img) or "")
            if txt:
                pages.append(PageText(page_number=idx, text=txt))
        return pages, bool(pages)
    except Exception as exc:
        logger.warning("PDF OCR fallback failed: %s", exc)
        return [], False


class DocumentProcessor:
    def __init__(self, max_upload_bytes: int = 25 * 1024 * 1024, enable_ocr: bool = False):
        self.max_upload_bytes = max_upload_bytes
        self.enable_ocr = enable_ocr
        self.last_ocr_used = False

    def _validate_bytes(self, file_bytes: bytes, ext: str, filename: str) -> None:
        if not file_bytes or len(file_bytes.strip()) == 0:
            raise DocumentProcessingError(f"Uploaded file '{filename}' is empty.")
        if len(file_bytes) > self.max_upload_bytes:
            raise DocumentProcessingError(
                f"File '{filename}' exceeds max upload limit ({self.max_upload_bytes} bytes)."
            )
        if ext == ".pdf" and not file_bytes.lstrip().startswith(b"%PDF-"):
            raise DocumentProcessingError(f"File '{filename}' does not have a valid %PDF- header.")
        if ext in ZIP_OFFICE_EXTENSIONS:
            if not file_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06")):
                raise DocumentProcessingError(f"File '{filename}' is not a valid Office OOXML archive.")
        if ext in {".txt", ".md", ".markdown"}:
            sample = file_bytes[:4096]
            if b"\x00" in sample:
                raise DocumentProcessingError(f"Text file '{filename}' appears to contain binary null bytes.")

    def extract_with_metadata(self, file_bytes: bytes, filename: str) -> ExtractionOutcome:
        safe_name = sanitize_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise DocumentProcessingError(
                f"Unsupported file format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        self._validate_bytes(file_bytes, ext, safe_name)
        doc_hash = compute_sha256(file_bytes)
        pages: List[PageText] = []
        ocr_used = False

        if ext in {".txt", ".md", ".markdown"}:
            text = clean_text(file_bytes.decode("utf-8", errors="replace"))
            if text:
                pages.append(PageText(page_number=1, text=text))

        elif ext == ".pdf":
            try:
                from pypdf import PdfReader
                try:
                    reader = PdfReader(io.BytesIO(file_bytes))
                    for idx, page in enumerate(reader.pages, start=1):
                        txt = clean_text(page.extract_text() or "")
                        if txt:
                            pages.append(PageText(page_number=idx, text=txt))
                except Exception as exc:
                    raise DocumentProcessingError(f"Corrupted or unreadable PDF '{safe_name}': {exc}") from exc
            except ImportError:
                pages = _extract_pdf_text_fallback(file_bytes)
                if not pages:
                    raise DocumentProcessingError("pypdf is required to parse compressed PDF streams.")

            if not any(p.text.strip() for p in pages) and self.enable_ocr:
                ocr_pages, used = _try_ocr_pdf(file_bytes)
                if used:
                    pages = ocr_pages
                    ocr_used = True

        elif ext == ".docx":
            try:
                import docx
                try:
                    doc = docx.Document(io.BytesIO(file_bytes))
                except Exception as exc:
                    raise DocumentProcessingError(f"Corrupted DOCX '{safe_name}': {exc}") from exc
                parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
                for table in doc.tables:
                    for row in table.rows:
                        cells = [c.text.strip() for c in row.cells if c.text.strip()]
                        if cells:
                            parts.append(" | ".join(cells))
                text = clean_text("\n".join(parts))
                if text:
                    pages.append(PageText(page_number=1, text=text))
            except ImportError:
                try:
                    text = _extract_docx_zip_fallback(file_bytes)
                    if text:
                        pages.append(PageText(page_number=1, text=text))
                except zipfile.BadZipFile as exc:
                    raise DocumentProcessingError(f"Corrupted DOCX archive '{safe_name}': {exc}") from exc

        elif ext == ".pptx":
            try:
                with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
                    slide_names = sorted(
                        [n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")],
                        key=lambda s: int("".join(ch for ch in Path(s).stem if ch.isdigit()) or "0"),
                    )
                    if not slide_names:
                        raise DocumentProcessingError(f"Invalid PPTX '{safe_name}': no slides found.")
                    for idx, slide_name in enumerate(slide_names, start=1):
                        root = ET.fromstring(zf.read(slide_name))
                        texts = [el.text for el in root.iter() if el.tag.endswith("}t") and el.text]
                        cleaned = clean_text(" ".join(texts))
                        if cleaned:
                            pages.append(PageText(page_number=idx, text=cleaned))
            except (zipfile.BadZipFile, ET.ParseError) as exc:
                raise DocumentProcessingError(f"Corrupted PPTX archive '{safe_name}': {exc}") from exc

        elif ext == ".xlsx":
            try:
                import openpyxl
                try:
                    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), data_only=True, read_only=True)
                    for idx, sheet in enumerate(wb.worksheets, start=1):
                        rows_out: List[str] = []
                        for row in sheet.iter_rows(values_only=True):
                            vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                            if vals:
                                rows_out.append(" | ".join(vals))
                        if rows_out:
                            pages.append(
                                PageText(page_number=idx, text=clean_text(f"{sheet.title}\n" + "\n".join(rows_out)))
                            )
                except Exception as exc:
                    raise DocumentProcessingError(f"Corrupted XLSX workbook '{safe_name}': {exc}") from exc
            except ImportError:
                try:
                    pages = _extract_xlsx_zip_fallback(file_bytes)
                except (zipfile.BadZipFile, ET.ParseError) as exc:
                    raise DocumentProcessingError(f"Corrupted XLSX archive '{safe_name}': {exc}") from exc

        self.last_ocr_used = ocr_used
        full_text = "\n\n".join(p.text for p in pages if p.text)
        if not full_text.strip():
            raise DocumentProcessingError(f"No readable text extracted from {safe_name}.")
        return ExtractionOutcome(
            pages=pages,
            full_text=full_text,
            doc_hash=doc_hash,
            safe_filename=safe_name,
            file_type=ext,
            ocr_used=ocr_used,
        )

    def extract(self, file_bytes: bytes, filename: str) -> Tuple[List[PageText], str, str]:
        outcome = self.extract_with_metadata(file_bytes, filename)
        return outcome.pages, outcome.full_text, outcome.doc_hash

    def process(
        self, file_bytes: bytes, filename: str, chunk_size: int = 500, chunk_overlap: int = 100
    ) -> Tuple[List[PageText], List[TextChunk], str, str]:
        outcome = self.extract_with_metadata(file_bytes, filename)
        chunks = chunk_pages(outcome.pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return outcome.pages, chunks, outcome.full_text, outcome.doc_hash
