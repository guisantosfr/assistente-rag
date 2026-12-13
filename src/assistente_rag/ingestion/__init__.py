"""Subpacote de ingestão e processamento de documentos."""

from assistente_rag.ingestion.pdf_extractor import (
    RawExtractedPage,
    RawExtractedPDF,
    extract_pdf,
)
from assistente_rag.ingestion.pipeline import process_directory, process_pdf
from assistente_rag.ingestion.storage import (
    compute_file_id,
    load_all_documents,
    load_document,
    save_document,
)
from assistente_rag.ingestion.text_cleaner import clean_page_text, count_words
from assistente_rag.ingestion.validator import discover_pdf_files, validate_pdf_file

__all__ = [
    "RawExtractedPDF",
    "RawExtractedPage",
    "clean_page_text",
    "compute_file_id",
    "count_words",
    "discover_pdf_files",
    "extract_pdf",
    "load_all_documents",
    "load_document",
    "process_directory",
    "process_pdf",
    "save_document",
    "validate_pdf_file",
]
