"""Testes unitários para limpeza e contagem de palavras em texto de páginas."""

import pytest

from assistente_rag.ingestion.text_cleaner import clean_page_text, count_words


@pytest.mark.parametrize("raw_text", ["", "   ", "\n\n\t  \r\n"])
def test_clean_page_text_returns_empty_for_blank_inputs(raw_text: str) -> None:
    assert clean_page_text(raw_text) == ""


def test_clean_page_text_normalizes_line_endings_and_preserves_paragraphs() -> None:
    raw = "Primeiro parágrafo.\r\n\r\n\r\n\r\nSegundo parágrafo.\rTerceira linha."

    cleaned = clean_page_text(raw)

    assert cleaned == "Primeiro parágrafo.\n\nSegundo parágrafo.\nTerceira linha."


def test_clean_page_text_removes_control_chars_and_extra_spaces() -> None:
    raw = "  Política\x00   de\t\tFérias\x0c  \n  Antecedência   mínima: 30 dias.  "

    cleaned = clean_page_text(raw)

    assert cleaned == "Política de Férias\nAntecedência mínima: 30 dias."


def test_clean_page_text_preserves_portuguese_accents_punctuation_and_case() -> None:
    raw = "Atenção: solicitação de férias (mín. 30 dias) — RH!"

    cleaned = clean_page_text(raw)

    assert cleaned == "Atenção: solicitação de férias (mín. 30 dias) — RH!"


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("Texto\u00a0com\u00a0NBSP", "Texto com NBSP"),
        ("\n\n  Linha A \n\n\n\n\n Linha B  \n\n", "Linha A\n\nLinha B"),
        ("Coluna 1\t\t\tColuna 2\r\nLinha 2", "Coluna 1 Coluna 2\nLinha 2"),
        ("Parágrafo 1\n\nParágrafo 2", "Parágrafo 1\n\nParágrafo 2"),
    ],
)
def test_clean_page_text_handles_common_pdf_artifacts(
    raw_text: str, expected: str
) -> None:
    assert clean_page_text(raw_text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        ("   \n\t ", 0),
        ("palavra", 1),
        ("Política de férias: 30 dias.", 5),
        ("Linha um\n\nLinha dois", 4),
    ],
)
def test_count_words(text: str, expected: int) -> None:
    assert count_words(text) == expected


@pytest.mark.parametrize("invalid_input", [None, 123, ["texto"], b"bytes"])
def test_text_cleaner_functions_reject_non_string_inputs(
    invalid_input: object,
) -> None:
    with pytest.raises(TypeError, match="raw_text"):
        clean_page_text(invalid_input)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="text"):
        count_words(invalid_input)  # type: ignore[arg-type]
