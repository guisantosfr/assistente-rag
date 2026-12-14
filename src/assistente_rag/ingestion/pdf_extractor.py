"""Extração de texto e metadados de arquivos PDF usando PyMuPDF."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pymupdf

from assistente_rag.exceptions import PDFExtractionError


def _freeze_str_mapping(value: Any, field_name: str) -> Mapping[str, str]:
    """Valida Mapping[str, str] e cria cópia defensiva imutável via MappingProxyType."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} deve ser um mapeamento (Mapping[str, str]).")

    copied: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise TypeError(
                f"Chaves e valores de {field_name} devem ser strings (str)."
            )
        copied[key] = item

    return MappingProxyType(copied)


@dataclass(frozen=True)
class RawExtractedPage:
    """Representa o texto bruto extraído de uma única página de PDF."""

    page_number: int
    raw_text: str

    def __post_init__(self) -> None:
        if isinstance(self.page_number, bool) or not isinstance(self.page_number, int):
            raise TypeError("page_number deve ser um inteiro (int).")
        if not isinstance(self.raw_text, str):
            raise TypeError("raw_text deve ser uma string (str).")
        if self.page_number < 1:
            raise ValueError("page_number deve ser maior ou igual a 1.")


@dataclass(frozen=True)
class RawExtractedPDF:
    """Resultado bruto da leitura de um PDF antes da limpeza e modelagem final."""

    total_pages: int
    metadata: Mapping[str, str]
    pages: tuple[RawExtractedPage, ...]

    def __post_init__(self) -> None:
        if isinstance(self.total_pages, bool) or not isinstance(self.total_pages, int):
            raise TypeError("total_pages deve ser um inteiro (int).")

        frozen_metadata = _freeze_str_mapping(self.metadata, "metadata")
        object.__setattr__(self, "metadata", frozen_metadata)

        if not isinstance(self.pages, tuple):
            raise TypeError("pages deve ser uma tupla (tuple).")
        for page in self.pages:
            if not isinstance(page, RawExtractedPage):
                raise TypeError(
                    "Todos os itens de pages devem ser do tipo RawExtractedPage."
                )

        if self.total_pages < 0:
            raise ValueError("total_pages não pode ser negativo.")
        if self.total_pages != len(self.pages):
            raise ValueError(
                f"total_pages ({self.total_pages}) deve corresponder à quantidade "
                f"de páginas extraídas ({len(self.pages)})."
            )

        expected_page_numbers = list(range(1, len(self.pages) + 1))
        actual_page_numbers = [page.page_number for page in self.pages]
        if actual_page_numbers != expected_page_numbers:
            if len(set(actual_page_numbers)) != len(actual_page_numbers):
                raise ValueError("pages não pode conter números de página duplicados.")
            raise ValueError(
                "pages deve conter páginas ordenadas em sequência contígua a partir "
                f"de 1 (esperado: {expected_page_numbers}, "
                f"obtido: {actual_page_numbers})."
            )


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

            pages = tuple(
                RawExtractedPage(
                    page_number=page_number,
                    raw_text=page.get_text("text"),
                )
                for page_number, page in enumerate(doc, start=1)
            )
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
