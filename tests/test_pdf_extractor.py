"""Testes unitários para extração de PDF com PyMuPDF."""

from pathlib import Path

import pytest

from assistente_rag.exceptions import PDFExtractionError
from assistente_rag.ingestion.pdf_extractor import extract_pdf


def test_extract_pdf_reads_pages_in_1_based_order_and_metadata(
    sample_pdf_path: Path,
) -> None:
    result = extract_pdf(sample_pdf_path)

    assert result.total_pages == 2
    assert len(result.pages) == 2

    assert result.pages[0].page_number == 1
    assert "antecedência mínima de 30 dias" in result.pages[0].raw_text

    assert result.pages[1].page_number == 2
    assert "Reembolso de despesas" in result.pages[1].raw_text

    assert result.metadata["title"] == "Política de Teste"
    assert result.metadata["author"] == "Equipe de RH"


def test_extract_pdf_preserves_blank_pages(pdf_with_blank_page_path: Path) -> None:
    result = extract_pdf(pdf_with_blank_page_path)

    assert result.total_pages == 2
    assert result.pages[0].page_number == 1
    assert "primeira página" in result.pages[0].raw_text

    assert result.pages[1].page_number == 2
    assert result.pages[1].raw_text.strip() == ""


def test_extract_pdf_raises_for_corrupted_file(corrupted_pdf_path: Path) -> None:
    with pytest.raises(PDFExtractionError, match="corrompido.pdf") as exc_info:
        extract_pdf(corrupted_pdf_path)

    assert exc_info.value.__cause__ is not None


def test_extract_pdf_accepts_string_path(sample_pdf_path: Path) -> None:
    result = extract_pdf(str(sample_pdf_path))

    assert result.total_pages == 2
    assert result.pages[0].page_number == 1


def test_extract_pdf_raises_for_password_protected_pdf(
    encrypted_pdf_path: Path,
) -> None:
    with pytest.raises(PDFExtractionError, match="protegido por senha"):
        extract_pdf(encrypted_pdf_path)


def test_extract_pdf_raises_for_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "nao_existe.pdf"

    with pytest.raises(PDFExtractionError, match="nao_existe.pdf"):
        extract_pdf(missing)
