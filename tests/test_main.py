"""Testes da interface de linha de comando (CLI)."""

import shutil
from pathlib import Path

import pytest

from assistente_rag.ingestion.storage import load_all_documents
from assistente_rag.main import main


def test_main_without_args_prints_help_and_returns_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "ingest" in captured.out


def test_main_ingest_directory_processes_pdfs(
    tmp_path: Path,
    sample_pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    input_dir.mkdir()
    shutil.copy2(sample_pdf_path, input_dir / sample_pdf_path.name)

    exit_code = main(
        [
            "ingest",
            "--input",
            str(input_dir),
            "--output",
            str(output_dir),
            "--category",
            "rh",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Documentos processados com sucesso: 1" in captured.out

    loaded = load_all_documents(output_dir)
    assert len(loaded) == 1
    assert loaded[0].category == "rh"


def test_main_ingest_single_pdf_file(
    tmp_path: Path,
    sample_pdf_path: Path,
) -> None:
    output_dir = tmp_path / "processed"

    exit_code = main(
        [
            "ingest",
            "--input",
            str(sample_pdf_path),
            "--output",
            str(output_dir),
        ]
    )

    assert exit_code == 0
    loaded = load_all_documents(output_dir)
    assert len(loaded) == 1
    assert loaded[0].filename == sample_pdf_path.name


def test_main_ingest_missing_input_returns_error_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "ingest",
            "--input",
            str(tmp_path / "nao_existe"),
            "--output",
            str(tmp_path / "processed"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Erro:" in captured.err
