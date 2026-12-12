"""Extração de texto e metadados de arquivos PDF usando PyMuPDF."""

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from assistente_rag.exceptions import PDFExtractionError


@dataclass(frozen=True)
class RawExtractedPage:
    """Representa o texto bruto extraído de uma única página de PDF."""

    page_number: int
    raw_text: str


@dataclass(frozen=True)
class RawExtractedPDF:
    """Resultado bruto da leitura de um PDF antes da limpeza e modelagem final."""

    total_pages: int
    metadata: dict[str, str]
    pages: list[RawExtractedPage]


def _normalize_metadata(raw_metadata: dict[str, object] | None) -> dict[str, str]:
    """Mantém apenas campos de metadados preenchidos convertidos para string."""
    if not raw_metadata:
        return {}
    return {
        str(key): str(value).strip()
        for key, value in raw_metadata.items()
        if value is not None and str(value).strip()
    }


def extract_pdf(file_path: Path | str) -> RawExtractedPDF:
    """Abre um PDF com PyMuPDF e extrai texto página por página (1-based)."""
    path = Path(file_path)

    try:
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise PDFExtractionError(
                    f"O PDF '{path.name}' está protegido por senha e não pôde ser lido."
                )

            pages = [
                RawExtractedPage(
                    page_number=page_number,
                    raw_text=page.get_text("text"),
                )
                for page_number, page in enumerate(doc, start=1)
            ]
            metadata = _normalize_metadata(doc.metadata)
            total_pages = doc.page_count
    except PDFExtractionError:
        raise
    except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
        raise PDFExtractionError(
            f"Falha ao extrair texto do PDF '{path.name}': {exc}"
        ) from exc

    return RawExtractedPDF(
        total_pages=total_pages,
        metadata=metadata,
        pages=pages,
    )
