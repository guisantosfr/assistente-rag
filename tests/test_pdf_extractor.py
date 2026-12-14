"""Testes unitários para extração de PDF com PyMuPDF."""

from pathlib import Path
from types import MappingProxyType

import pymupdf
import pytest

from assistente_rag.exceptions import PDFExtractionError
from assistente_rag.ingestion.pdf_extractor import (
    RawExtractedPage,
    RawExtractedPDF,
    extract_pdf,
)


def test_extract_pdf_reads_pages_in_1_based_order_and_metadata(
    sample_pdf_path: Path,
) -> None:
    result = extract_pdf(sample_pdf_path)

    assert result.total_pages == 2
    assert isinstance(result.pages, tuple)
    assert isinstance(result.metadata, MappingProxyType)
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


def test_raw_extracted_models_enforce_immutability_and_invariants() -> None:
    raw_metadata = {"title": "Manual"}
    page = RawExtractedPage(page_number=1, raw_text="conteúdo")
    extracted = RawExtractedPDF(
        total_pages=1,
        metadata=raw_metadata,
        pages=(page,),
    )

    assert isinstance(extracted.metadata, MappingProxyType)
    assert isinstance(extracted.pages, tuple)

    with pytest.raises(TypeError):
        extracted.metadata["title"] = "Alterado"  # type: ignore[index]

    raw_metadata["title"] = "Alterado Externamente"
    assert extracted.metadata["title"] == "Manual"

    with pytest.raises(TypeError, match="page_number"):
        RawExtractedPage(page_number=True, raw_text="ok")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="raw_text"):
        RawExtractedPage(page_number=1, raw_text=123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="page_number"):
        RawExtractedPage(page_number=0, raw_text="ok")

    with pytest.raises(TypeError, match="pages"):
        RawExtractedPDF(
            total_pages=1,
            metadata={},
            pages=[page],  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError, match="metadata"):
        RawExtractedPDF(
            total_pages=0,
            metadata={"title": 123},  # type: ignore[dict-item]
            pages=(),
        )

    with pytest.raises(ValueError, match="total_pages"):
        RawExtractedPDF(total_pages=2, metadata={}, pages=(page,))

    with pytest.raises(ValueError, match="duplicados"):
        RawExtractedPDF(
            total_pages=2,
            metadata={},
            pages=(
                RawExtractedPage(page_number=1, raw_text="a"),
                RawExtractedPage(page_number=1, raw_text="b"),
            ),
        )

    for invalid_sequence in [(2, 1), (1, 3)]:
        with pytest.raises(ValueError, match="sequência contígua"):
            RawExtractedPDF(
                total_pages=2,
                metadata={},
                pages=(
                    RawExtractedPage(page_number=invalid_sequence[0], raw_text="a"),
                    RawExtractedPage(page_number=invalid_sequence[1], raw_text="b"),
                ),
            )


def test_extract_pdf_handles_valid_pdf_without_relevant_metadata(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "sem_metadados.pdf"
    doc = pymupdf.open()
    try:
        page = doc.new_page()
        page.insert_textbox(
            pymupdf.Rect(72, 72, 523, 770),
            "Conteúdo válido sem metadados preenchidos.",
            fontsize=11,
            fontname="helv",
        )
        doc.set_metadata(
            {
                "title": "   ",
                "author": "",
                "subject": "   ",
                "keywords": "",
                "creator": "",
                "producer": "",
            }
        )
        doc.save(pdf_path)
    finally:
        doc.close()

    result = extract_pdf(pdf_path)

    assert result.total_pages == 1
    assert isinstance(result.pages, tuple)
    assert len(result.pages) == 1
    assert result.pages[0].page_number == 1
    assert "sem metadados preenchidos" in result.pages[0].raw_text
    assert isinstance(result.metadata, MappingProxyType)
    for absent_key in ("title", "author", "subject", "keywords", "creator", "producer"):
        assert absent_key not in result.metadata
    assert all(
        isinstance(key, str) and isinstance(value, str) and value.strip() != ""
        for key, value in result.metadata.items()
    )
