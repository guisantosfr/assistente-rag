"""Testes unitários para validação e descoberta de arquivos PDF."""

from pathlib import Path

import pytest

from assistente_rag.exceptions import (
    AssistenteRAGError,
    EmptyFileError,
    FileNotFoundValidationError,
    FileTooLargeError,
    FileValidationError,
    PDFExtractionError,
    StorageError,
    UnsupportedFileTypeError,
)
from assistente_rag.ingestion.validator import discover_pdf_files, validate_pdf_file


@pytest.mark.parametrize("filename", ["manual.pdf", "POLITICA.PDF", "Guia.Pdf"])
def test_validate_pdf_file_accepts_valid_pdf_extensions(
    tmp_path: Path, filename: str
) -> None:
    pdf_file = tmp_path / filename
    pdf_file.write_bytes(b"%PDF-1.4\nconteudo de exemplo")

    result = validate_pdf_file(pdf_file)

    assert result == pdf_file.resolve()


def test_validate_pdf_file_accepts_string_path(tmp_path: Path) -> None:
    pdf_file = tmp_path / "documento.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\nconteudo")

    result = validate_pdf_file(str(pdf_file))

    assert result == pdf_file.resolve()


def test_validate_pdf_file_raises_when_file_not_found(tmp_path: Path) -> None:
    missing_file = tmp_path / "inexistente.pdf"

    with pytest.raises(FileNotFoundValidationError):
        validate_pdf_file(missing_file)


def test_validate_pdf_file_raises_when_path_is_directory(tmp_path: Path) -> None:
    with pytest.raises(FileValidationError):
        validate_pdf_file(tmp_path)


@pytest.mark.parametrize(
    "filename", ["notas.txt", "relatorio.docx", "dados.csv", "sem_ext"]
)
def test_validate_pdf_file_raises_for_unsupported_extension(
    tmp_path: Path, filename: str
) -> None:
    invalid_file = tmp_path / filename
    invalid_file.write_text("conteudo qualquer", encoding="utf-8")

    with pytest.raises(UnsupportedFileTypeError):
        validate_pdf_file(invalid_file)


def test_validate_pdf_file_raises_when_file_is_empty(tmp_path: Path) -> None:
    empty_pdf = tmp_path / "vazio.pdf"
    empty_pdf.write_bytes(b"")

    with pytest.raises(EmptyFileError):
        validate_pdf_file(empty_pdf)


def test_validate_pdf_file_raises_when_file_exceeds_max_size(tmp_path: Path) -> None:
    large_pdf = tmp_path / "grande.pdf"
    large_pdf.write_bytes(b"a" * 2048)  # 2 KB

    # Limite bem menor que 2 KB (~0.001 MB ≈ 1048 bytes)
    with pytest.raises(FileTooLargeError):
        validate_pdf_file(large_pdf, max_size_mb=0.001)


@pytest.mark.parametrize(
    "invalid_limit",
    [0, -1, -0.5, float("nan"), float("inf"), float("-inf"), True, False, "10"],
)
def test_validate_pdf_file_raises_when_max_size_is_invalid(
    tmp_path: Path, invalid_limit: object
) -> None:
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4\n")

    with pytest.raises(ValueError, match="max_size_mb"):
        validate_pdf_file(pdf_file, max_size_mb=invalid_limit)  # type: ignore[arg-type]


@pytest.mark.parametrize("payload", [b"texto comum sem cabecalho", b"%PD"])
def test_validate_pdf_file_raises_when_magic_header_is_not_pdf(
    tmp_path: Path, payload: bytes
) -> None:
    fake_pdf = tmp_path / "falso.pdf"
    fake_pdf.write_bytes(payload)

    with pytest.raises(UnsupportedFileTypeError, match="não corresponde a um PDF"):
        validate_pdf_file(fake_pdf)


def test_discover_pdf_files_returns_sorted_pdfs_non_recursive(tmp_path: Path) -> None:
    (tmp_path / "b_manual.pdf").write_bytes(b"%PDF-1.4\n")
    (tmp_path / "a_politica.PDF").write_bytes(b"%PDF-1.4\n")
    (tmp_path / "leia_me.txt").write_text("ignorar", encoding="utf-8")

    subdir = tmp_path / "subpasta"
    subdir.mkdir()
    (subdir / "c_interno.pdf").write_bytes(b"%PDF-1.4\n")

    found = discover_pdf_files(tmp_path, recursive=False)

    assert [path.name for path in found] == ["a_politica.PDF", "b_manual.pdf"]


def test_discover_pdf_files_recursive_includes_subdirectories(tmp_path: Path) -> None:
    (tmp_path / "raiz.pdf").write_bytes(b"%PDF-1.4\n")
    subdir = tmp_path / "rh"
    subdir.mkdir()
    (subdir / "ferias.pdf").write_bytes(b"%PDF-1.4\n")
    (subdir / "anotacoes.md").write_text("ignorar", encoding="utf-8")

    found = discover_pdf_files(tmp_path, recursive=True)

    assert len(found) == 2
    assert {path.name for path in found} == {"raiz.pdf", "ferias.pdf"}
    assert found == sorted(found)


def test_discover_pdf_files_returns_empty_list_when_no_pdfs(tmp_path: Path) -> None:
    (tmp_path / "arquivo.txt").write_text("sem pdf", encoding="utf-8")

    assert discover_pdf_files(tmp_path) == []


def test_discover_pdf_files_raises_when_directory_not_found(tmp_path: Path) -> None:
    missing_dir = tmp_path / "nao_existe"

    with pytest.raises(FileNotFoundValidationError):
        discover_pdf_files(missing_dir)


def test_discover_pdf_files_raises_when_path_is_file(tmp_path: Path) -> None:
    single_file = tmp_path / "unico.pdf"
    single_file.write_bytes(b"%PDF-1.4\n")

    with pytest.raises(FileValidationError):
        discover_pdf_files(single_file)


def test_discover_pdf_files_ignores_directory_ending_with_pdf_and_accepts_accents(
    tmp_path: Path,
) -> None:
    (tmp_path / "falso.pdf").mkdir()
    accented = tmp_path / "Política de Férias (2026).pdf"
    accented.write_bytes(b"%PDF-1.4\nconteudo")

    found = discover_pdf_files(tmp_path)

    assert found == [accented.resolve()]
    assert validate_pdf_file(accented) == accented.resolve()


@pytest.mark.parametrize(
    "exc_class",
    [
        FileValidationError,
        FileNotFoundValidationError,
        UnsupportedFileTypeError,
        EmptyFileError,
        FileTooLargeError,
        PDFExtractionError,
        StorageError,
    ],
)
def test_domain_exceptions_inherit_from_base_error(
    exc_class: type[Exception],
) -> None:
    assert issubclass(exc_class, AssistenteRAGError)
