"""Subpacote de ingestão e processamento de documentos."""

from assistente_rag.ingestion.pdf_extractor import (
    RawExtractedPage,
    RawExtractedPDF,
    extract_pdf,
)
from assistente_rag.ingestion.text_cleaner import clean_page_text, count_words
from assistente_rag.ingestion.validator import discover_pdf_files, validate_pdf_file

__all__ = [
    "RawExtractedPDF",
    "RawExtractedPage",
    "clean_page_text",
    "count_words",
    "discover_pdf_files",
    "extract_pdf",
    "validate_pdf_file",
]
