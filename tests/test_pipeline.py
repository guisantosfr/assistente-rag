"""Testes de integração do pipeline de ingestão de PDFs."""

import shutil
from pathlib import Path

import pytest

from assistente_rag.exceptions import (
    FileNotFoundValidationError,
    PDFExtractionError,
    UnsupportedFileTypeError,
)
from assistente_rag.ingestion.pipeline import process_directory, process_pdf
from assistente_rag.ingestion.storage import load_all_documents


def test_process_pdf_builds_complete_document(sample_pdf_path: Path) -> None:
    document = process_pdf(sample_pdf_path, category="rh")

    assert len(document.document_id) == 24
    assert document.filename == "politica_teste.pdf"
    assert document.category == "rh"
    assert document.total_pages == 2
    assert document.non_empty_pages == 2
    assert document.total_chars > 0
    assert document.total_words > 0
    assert document.extracted_at.endswith("+00:00")
    assert document.metadata["title"] == "Política de Teste"
    assert [page.page_number for page in document.pages] == [1, 2]
    assert all(not page.is_empty for page in document.pages)


def test_process_pdf_counts_blank_pages_correctly(
    pdf_with_blank_page_path: Path,
) -> None:
    document = process_pdf(pdf_with_blank_page_path)

    assert document.total_pages == 2
    assert document.non_empty_pages == 1
    assert document.pages[0].is_empty is False
    assert document.pages[1].is_empty is True
    assert document.pages[1].char_count == 0
    assert document.pages[1].word_count == 0


def test_process_pdf_propagates_domain_errors(
    tmp_path: Path,
    fake_pdf_path: Path,
    corrupted_pdf_path: Path,
    encrypted_pdf_path: Path,
) -> None:
    with pytest.raises(FileNotFoundValidationError):
        process_pdf(tmp_path / "nao_existe.pdf")

    with pytest.raises(UnsupportedFileTypeError):
        process_pdf(fake_pdf_path)

    with pytest.raises(PDFExtractionError):
        process_pdf(corrupted_pdf_path)

    with pytest.raises(PDFExtractionError):
        process_pdf(encrypted_pdf_path)


def test_process_directory_processes_valid_pdfs_and_isolates_failures(
    tmp_path: Path,
    sample_pdf_path: Path,
    pdf_with_blank_page_path: Path,
    corrupted_pdf_path: Path,
) -> None:
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    input_dir.mkdir()

    shutil.copy2(sample_pdf_path, input_dir / sample_pdf_path.name)
    shutil.copy2(pdf_with_blank_page_path, input_dir / pdf_with_blank_page_path.name)
    shutil.copy2(corrupted_pdf_path, input_dir / corrupted_pdf_path.name)
    (input_dir / "ignorar.txt").write_text("nao e pdf", encoding="utf-8")

    report = process_directory(input_dir, output_dir, category="corporativo")

    assert report.success_count == 2
    assert report.error_count == 1
    assert corrupted_pdf_path.name in report.errors
    assert len(report.output_files) == 2

    loaded_docs = load_all_documents(output_dir)
    assert len(loaded_docs) == 2
    assert {doc.filename for doc in loaded_docs} == {
        sample_pdf_path.name,
        pdf_with_blank_page_path.name,
    }
    assert all(doc.category == "corporativo" for doc in loaded_docs)


def test_process_directory_handles_empty_folder(tmp_path: Path) -> None:
    input_dir = tmp_path / "vazio"
    output_dir = tmp_path / "saida"
    input_dir.mkdir()

    report = process_directory(input_dir, output_dir)

    assert report.success_count == 0
    assert report.error_count == 0
    assert report.output_files == ()
    assert output_dir.exists()


def test_process_directory_recursive_keeps_distinct_error_keys_for_same_filename(
    tmp_path: Path,
    sample_pdf_path: Path,
    corrupted_pdf_path: Path,
) -> None:
    input_dir = tmp_path / "raw"
    sub_a = input_dir / "area_a"
    sub_b = input_dir / "area_b"
    output_dir = tmp_path / "processed"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)

    shutil.copy2(sample_pdf_path, sub_a / sample_pdf_path.name)
    shutil.copy2(corrupted_pdf_path, sub_a / "falha.pdf")
    shutil.copy2(corrupted_pdf_path, sub_b / "falha.pdf")

    report = process_directory(input_dir, output_dir, recursive=True)

    assert report.success_count == 1
    assert report.error_count == 2
    assert "area_a/falha.pdf" in report.errors
    assert "area_b/falha.pdf" in report.errors


def test_process_directory_is_idempotent_without_duplicating_jsons(
    tmp_path: Path,
    sample_pdf_path: Path,
) -> None:
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    input_dir.mkdir()
    shutil.copy2(sample_pdf_path, input_dir / sample_pdf_path.name)

    first = process_directory(input_dir, output_dir)
    second = process_directory(input_dir, output_dir)

    assert first.output_files == second.output_files
    assert len(list(output_dir.glob("*.json"))) == 1
