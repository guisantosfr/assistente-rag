"""Orquestração do pipeline de ingestão de documentos PDF."""

import logging
from datetime import UTC, datetime
from pathlib import Path

from assistente_rag.exceptions import AssistenteRAGError
from assistente_rag.ingestion.pdf_extractor import extract_pdf
from assistente_rag.ingestion.storage import compute_file_id, save_document
from assistente_rag.ingestion.text_cleaner import clean_page_text, count_words
from assistente_rag.ingestion.validator import (
    DEFAULT_MAX_SIZE_MB,
    discover_pdf_files,
    validate_pdf_file,
)
from assistente_rag.models import BatchIngestionReport, Document, PageContent

logger = logging.getLogger(__name__)


def process_pdf(
    file_path: Path | str,
    category: str = "geral",
    max_size_mb: float = DEFAULT_MAX_SIZE_MB,
) -> Document:
    """Executa o pipeline completo para um único PDF e retorna um Document."""
    validated_path = validate_pdf_file(file_path, max_size_mb=max_size_mb)
    raw_pdf = extract_pdf(validated_path)

    pages: list[PageContent] = []
    for raw_page in raw_pdf.pages:
        cleaned_text = clean_page_text(raw_page.raw_text)
        char_count = len(cleaned_text)
        word_count = count_words(cleaned_text)
        pages.append(
            PageContent(
                page_number=raw_page.page_number,
                text=cleaned_text,
                char_count=char_count,
                word_count=word_count,
                is_empty=char_count == 0,
            )
        )

    non_empty_pages = sum(1 for page in pages if not page.is_empty)
    total_chars = sum(page.char_count for page in pages)
    total_words = sum(page.word_count for page in pages)

    return Document(
        document_id=compute_file_id(validated_path),
        filename=validated_path.name,
        source_path=str(validated_path),
        category=category,
        total_pages=raw_pdf.total_pages,
        non_empty_pages=non_empty_pages,
        total_chars=total_chars,
        total_words=total_words,
        extracted_at=datetime.now(UTC).isoformat(),
        metadata=raw_pdf.metadata,
        pages=tuple(pages),
    )


def process_directory(
    input_dir: Path | str,
    output_dir: Path | str,
    category: str = "geral",
    recursive: bool = False,
    max_size_mb: float = DEFAULT_MAX_SIZE_MB,
) -> BatchIngestionReport:
    """Processa todos os PDFs de um diretório, salvando JSONs e isolando falhas."""
    resolved_input_dir = Path(input_dir).resolve()
    pdf_files = discover_pdf_files(resolved_input_dir, recursive=recursive)

    target_output_dir = Path(output_dir)
    target_output_dir.mkdir(parents=True, exist_ok=True)

    processed_documents: list[Document] = []
    output_files: list[str] = []
    errors: dict[str, str] = {}

    for pdf_path in pdf_files:
        error_key = (
            str(pdf_path.relative_to(resolved_input_dir))
            if recursive
            else pdf_path.name
        )
        try:
            document = process_pdf(
                pdf_path,
                category=category,
                max_size_mb=max_size_mb,
            )
            saved_path = save_document(document, target_output_dir)
        except AssistenteRAGError as exc:
            logger.warning("Falha ao processar '%s': %s", error_key, exc)
            errors[error_key] = str(exc)
            continue

        processed_documents.append(document)
        output_files.append(str(saved_path))
        logger.info(
            "Documento '%s' processado (%d páginas) -> %s",
            document.filename,
            document.total_pages,
            saved_path.name,
        )

    return BatchIngestionReport(
        processed_documents=tuple(processed_documents),
        output_files=tuple(output_files),
        errors=errors,
    )
