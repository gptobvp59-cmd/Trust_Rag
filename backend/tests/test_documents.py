import io
import unittest
import zipfile
from backend.app.core.document_processor import DocumentProcessor, sanitize_filename
from backend.app.utils.exceptions import DocumentProcessingError


def _make_docx_bytes(paragraph: str, table_cell: str) -> bytes:
    from docx import Document
    doc = Document()
    doc.add_paragraph(paragraph)
    table = doc.add_table(rows=1, cols=1)
    table.cell(0, 0).text = table_cell
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_pptx_bytes(slide1: str, slide2: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "ppt/slides/slide1.xml",
            f'<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><a:t>{slide1}</a:t></p:sld>',
        )
        zf.writestr(
            "ppt/slides/slide2.xml",
            f'<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><a:t>{slide2}</a:t></p:sld>',
        )
    return buf.getvalue()


def _make_xlsx_bytes(cell_text: str, cell_num: str) -> bytes:
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws["A1"] = cell_text
    ws["B1"] = float(cell_num)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _make_minimal_pdf_bytes(text: str) -> bytes:
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    pdf.drawString(72, 720, text)
    pdf.save()
    return buf.getvalue()


class TestDocumentProcessor(unittest.TestCase):
    def setUp(self):
        self.proc = DocumentProcessor()

    def test_txt_and_markdown_extraction(self):
        sample = ("# Title\n\nTrustRAG verifies claims against retrieved evidence. " * 25).encode("utf-8")
        pages, chunks, full_text, doc_hash = self.proc.process(
            sample, "notes.md", chunk_size=120, chunk_overlap=20
        )
        self.assertEqual(len(pages), 1)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(len(doc_hash), 64)
        self.assertIn("TrustRAG verifies claims", full_text)

    def test_docx_paragraphs_and_tables_extraction(self):
        docx_bytes = _make_docx_bytes(
            "TrustRAG decomposes LLM answers into atomic claims.",
            "Hybrid retrieval combines FAISS and BM25.",
        )
        pages, chunks, full_text, _ = self.proc.process(docx_bytes, "paper.docx")
        self.assertEqual(len(pages), 1)
        self.assertIn("atomic claims", full_text)
        self.assertIn("FAISS and BM25", full_text)
        self.assertGreaterEqual(len(chunks), 1)

    def test_pptx_slides_extraction(self):
        pptx_bytes = _make_pptx_bytes("Slide one covers NLI verification.", "Slide two covers abstention.")
        pages, chunks, full_text, _ = self.proc.process(pptx_bytes, "deck.pptx")
        self.assertEqual(len(pages), 2)
        self.assertIn("NLI verification", full_text)
        self.assertIn("abstention", full_text)

    def test_xlsx_sheet_extraction(self):
        xlsx_bytes = _make_xlsx_bytes("FaithfulnessScore", "0.92")
        pages, chunks, full_text, _ = self.proc.process(xlsx_bytes, "results.xlsx")
        self.assertEqual(len(pages), 1)
        self.assertIn("FaithfulnessScore", full_text)
        self.assertIn("0.92", full_text)

    def test_minimal_pdf_extraction(self):
        pdf_bytes = _make_minimal_pdf_bytes("TrustRAG CPU verification benchmark document")
        pages, chunks, full_text, _ = self.proc.process(pdf_bytes, "spec.pdf")
        self.assertEqual(len(pages), 1)
        self.assertIn("TrustRAG CPU verification", full_text)

    def test_validation_rejects_corrupt_invalid_and_oversized(self):
        with self.assertRaises(DocumentProcessingError):
            self.proc.process(b"", "empty.txt")
        with self.assertRaises(DocumentProcessingError):
            self.proc.process(b"not a pdf header", "fake.pdf")
        with self.assertRaises(DocumentProcessingError):
            self.proc.process(b"not a zip archive", "corrupt.docx")
        with self.assertRaises(DocumentProcessingError):
            self.proc.process(b"MZbinary", "malware.exe")
        with self.assertRaises(DocumentProcessingError):
            self.proc.process(b"a" * (26 * 1024 * 1024), "huge.txt")

    def test_filename_sanitization(self):
        self.assertEqual(sanitize_filename("../../etc/passwd"), "passwd")
        self.assertEqual(sanitize_filename("..\\..\\secret\\my report?.pdf"), "my report_.pdf")


if __name__ == "__main__":
    unittest.main()
