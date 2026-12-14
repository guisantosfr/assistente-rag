"""Testes da interface de linha de comando (CLI)."""

import shutil
from pathlib import Path

import pandas as pd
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
    assert "analyze" in captured.out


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
    assert "Caminho de entrada não encontrado" in captured.err


def test_main_analyze_runs_on_processed_directory_and_exports_csv(
    tmp_path: Path,
    pdf_with_blank_page_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    processed_dir = tmp_path / "processed"
    csv_path = processed_dir / "pages_summary.csv"

    assert (
        main(
            [
                "ingest",
                "--input",
                str(pdf_with_blank_page_path),
                "--output",
                str(processed_dir),
            ]
        )
        == 0
    )

    exit_code = main(
        [
            "analyze",
            "--input",
            str(processed_dir),
            "--min-words",
            "10",
            "--export-csv",
            str(csv_path),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Resumo Estatístico do Corpus" in captured.out
    assert "empty_page" in captured.out
    assert csv_path.exists()


def test_main_analyze_missing_directory_returns_error_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["analyze", "--input", str(tmp_path / "inexistente")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Erro:" in captured.err


def test_main_ingest_reports_partial_batch_errors_on_stderr(
    tmp_path: Path,
    sample_pdf_path: Path,
    corrupted_pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    input_dir.mkdir()
    shutil.copy2(sample_pdf_path, input_dir / sample_pdf_path.name)
    shutil.copy2(corrupted_pdf_path, input_dir / corrupted_pdf_path.name)

    exit_code = main(["ingest", "--input", str(input_dir), "--output", str(output_dir)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Documentos processados com sucesso: 1" in captured.out
    assert "Arquivos com erro (1):" in captured.err
    assert corrupted_pdf_path.name in captured.err


def test_main_analyze_empty_directory_and_invalid_min_words(
    tmp_path: Path,
    sample_pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    empty_dir = tmp_path / "vazio"
    empty_dir.mkdir()

    assert main(["analyze", "--input", str(empty_dir)]) == 0
    assert "Nenhum documento processado" in capsys.readouterr().out

    processed_dir = tmp_path / "processed"
    assert (
        main(
            ["ingest", "--input", str(sample_pdf_path), "--output", str(processed_dir)]
        )
        == 0
    )
    capsys.readouterr()

    with pytest.raises(SystemExit) as exc_info:
        main(["analyze", "--input", str(processed_dir), "--min-words", "-1"])

    assert exc_info.value.code == 2
    assert "maior ou igual a zero" in capsys.readouterr().err


def test_main_end_to_end_recursive_ingest_and_analyze_csv(
    tmp_path: Path,
    sample_pdf_path: Path,
    pdf_with_blank_page_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    nested = raw_dir / "subpasta"
    processed_dir = tmp_path / "processed"
    csv_path = processed_dir / "pages_summary.csv"
    nested.mkdir(parents=True)

    shutil.copy2(sample_pdf_path, raw_dir / sample_pdf_path.name)
    shutil.copy2(pdf_with_blank_page_path, nested / pdf_with_blank_page_path.name)

    assert (
        main(
            [
                "ingest",
                "--input",
                str(raw_dir),
                "--output",
                str(processed_dir),
                "--recursive",
                "--category",
                "corporativo",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "analyze",
                "--input",
                str(processed_dir),
                "--export-csv",
                str(csv_path),
            ]
        )
        == 0
    )

    df = pd.read_csv(csv_path)
    assert len(df) == 4
    assert int(df["is_empty"].sum()) == 1
    assert set(df["category"]) == {"corporativo"}


@pytest.mark.parametrize("bad_category", ["", "   "])
def test_main_ingest_rejects_empty_category(
    tmp_path: Path,
    sample_pdf_path: Path,
    bad_category: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "ingest",
                "--input",
                str(sample_pdf_path),
                "--output",
                str(tmp_path / "processed"),
                "--category",
                bad_category,
            ]
        )

    assert exc_info.value.code == 2
    assert "categoria não pode ser vazia" in capsys.readouterr().err


def test_main_ingest_strips_whitespace_from_category(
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
            "--category",
            "  corporativo  ",
        ]
    )

    assert exit_code == 0
    loaded = load_all_documents(output_dir)
    assert loaded[0].category == "corporativo"


@pytest.mark.parametrize("bad_max_size", ["0", "-5", "nan", "inf", "-inf", "abc"])
def test_main_ingest_rejects_invalid_max_size_mb(
    tmp_path: Path,
    sample_pdf_path: Path,
    bad_max_size: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "ingest",
                "--input",
                str(sample_pdf_path),
                "--output",
                str(tmp_path / "processed"),
                f"--max-size-mb={bad_max_size}",
            ]
        )

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "finito e maior que zero" in err or "número válido" in err


def test_main_ingest_rejects_special_non_file_non_dir_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    special_path = tmp_path / "especial"
    special_path.write_text("placeholder", encoding="utf-8")

    monkeypatch.setattr(Path, "is_file", lambda self: False)
    monkeypatch.setattr(Path, "is_dir", lambda self: False)

    exit_code = main(
        [
            "ingest",
            "--input",
            str(special_path),
            "--output",
            str(tmp_path / "processed"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "não é um arquivo ou diretório válido" in captured.err


def test_main_ingest_single_file_error_returns_code_one_without_report(
    tmp_path: Path,
    corrupted_pdf_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "ingest",
            "--input",
            str(corrupted_pdf_path),
            "--output",
            str(tmp_path / "processed"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "Erro:" in captured.err
