"""Subpacote de ingestão e processamento de documentos."""

from assistente_rag.ingestion.validator import discover_pdf_files, validate_pdf_file

__all__ = [
    "discover_pdf_files",
    "validate_pdf_file",
]
