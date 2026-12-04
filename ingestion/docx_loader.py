"""Extract bounded, readable text from Word .docx files without running macros."""

import hashlib
import io
import zipfile
from xml.etree import ElementTree

from config import settings
from ingestion.pdf_loader import ExtractedPage, PDFProcessingError
from ingestion.text_cleaner import TextCleaner


class DocxLoader:
    MAX_XML_BYTES = 8 * 1024 * 1024
    MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
    MAX_TEXT_CHARS = 300_000
    SECTION_CHARS = 3000
    WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    @classmethod
    def validate_docx_bytes(cls, file_bytes: bytes, filename: str) -> None:
        if not filename.lower().endswith(".docx"):
            raise PDFProcessingError("Only .docx Word files are accepted.")
        if not file_bytes or len(file_bytes) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            raise PDFProcessingError("The Word file is empty or exceeds the upload limit.")
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
                members = archive.infolist()
                if (len(members) > 1000 or
                        sum(member.file_size for member in members) > cls.MAX_ARCHIVE_BYTES or
                        "[Content_Types].xml" not in archive.namelist() or
                        "word/document.xml" not in archive.namelist() or
                        archive.getinfo("word/document.xml").file_size > cls.MAX_XML_BYTES):
                    raise PDFProcessingError("The Word file is too complex or is not a valid .docx file.")
        except (zipfile.BadZipFile, KeyError, OSError) as error:
            raise PDFProcessingError("The Word file could not be opened.") from error

    @classmethod
    def load_and_extract(cls, file_bytes: bytes, filename: str):
        cls.validate_docx_bytes(file_bytes, filename)
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
                xml = archive.read("word/document.xml")
            if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:
                raise PDFProcessingError("The Word file contains unsupported XML declarations.")
            root = ElementTree.fromstring(xml)
        except (zipfile.BadZipFile, ElementTree.ParseError, OSError, RuntimeError) as error:
            raise PDFProcessingError("The Word document text could not be read.") from error

        paragraphs = []
        total_chars = 0
        for paragraph in root.iter(cls.WORD + "p"):
            pieces = []
            for node in paragraph.iter():
                if node.tag == cls.WORD + "t" and node.text:
                    pieces.append(node.text)
                elif node.tag == cls.WORD + "tab":
                    pieces.append("\t")
                elif node.tag in {cls.WORD + "br", cls.WORD + "cr"}:
                    pieces.append("\n")
            text = TextCleaner.sanitize_text("".join(pieces)).strip()
            if text:
                total_chars += len(text)
                if total_chars > cls.MAX_TEXT_CHARS:
                    raise PDFProcessingError("This Word file has too much text to prepare on this server. Split it into smaller files.")
                paragraphs.append(text)
        if not paragraphs:
            raise PDFProcessingError("This Word file has no readable text.")

        sections = []
        current = []
        current_chars = 0
        for paragraph in paragraphs:
            # Split oversized paragraphs without changing their original order.
            while paragraph:
                space = cls.SECTION_CHARS - current_chars - (2 if current else 0)
                if space <= 0:
                    sections.append("\n\n".join(current))
                    current, current_chars = [], 0
                    continue
                if len(paragraph) <= space:
                    current.append(paragraph)
                    current_chars += len(paragraph) + (2 if len(current) > 1 else 0)
                    break
                boundary = paragraph.rfind(" ", 0, space + 1)
                if boundary < space // 2:
                    boundary = space
                current.append(paragraph[:boundary].strip())
                sections.append("\n\n".join(current))
                paragraph = paragraph[boundary:].strip()
                current, current_chars = [], 0
        if current:
            sections.append("\n\n".join(current))

        pages = [ExtractedPage(number, text, text, False) for number, text in enumerate(sections, 1)]
        summary = {
            "file_hash": hashlib.sha256(file_bytes).hexdigest(),
            "file_size_bytes": len(file_bytes),
            "total_pages": len(pages),
            "low_text_pages": [],
            "ocr_needed": False,
            "ocr_warning": None,
        }
        return pages, summary
