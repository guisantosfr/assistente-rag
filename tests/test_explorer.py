"""Testes unitários para exploração e estatísticas de documentos com Pandas e NumPy."""

from pathlib import Path

import pandas as pd
import pytest

from assistente_rag.analysis.explorer import (
    PAGES_COLUMNS,
    compute_corpus_stats,
    documents_to_pages_dataframe,
    export_pages_csv,
    flag_suspect_pages,
    format_analysis_report,
    summarize_by_document,
)
from assistente_rag.models import Document, PageContent


def _sample_documents() -> list[Document]:
    doc1 = Document(
        document_id="doc000000001",
        filename="politica_rh.pdf",
        source_path="/tmp/politica_rh.pdf",
        category="rh",
        total_pages=3,
        non_empty_pages=2,
        total_chars=300,
        total_words=50,
        extracted_at="2026-12-13T12:00:00+00:00",
        metadata={},
        pages=[
            PageContent(
                page_number=1,
                text="texto capa",
                char_count=60,
                word_count=10,
                is_empty=False,
            ),
            PageContent(
                page_number=2,
                text="texto principal",
                char_count=240,
                word_count=40,
                is_empty=False,
            ),
            PageContent(
                page_number=3,
                text="",
                char_count=0,
                word_count=0,
                is_empty=True,
            ),
        ],
    )
    doc2 = Document(
        document_id="doc000000002",
        filename="guia_ti.pdf",
        source_path="/tmp/guia_ti.pdf",
        category="ti",
        total_pages=2,
        non_empty_pages=2,
        total_chars=350,
        total_words=65,
        extracted_at="2026-12-13T12:00:00+00:00",
        metadata={},
        pages=[
            PageContent(
                page_number=1,
                text="curta",
                char_count=30,
                word_count=5,
                is_empty=False,
            ),
            PageContent(
                page_number=2,
                text="texto longo",
                char_count=320,
                word_count=60,
                is_empty=False,
            ),
        ],
    )
    return [doc1, doc2]


def test_documents_to_pages_dataframe_builds_expected_schema_and_tokens() -> None:
    df = documents_to_pages_dataframe(_sample_documents())

    assert list(df.columns) == PAGES_COLUMNS
    assert len(df) == 5
    # 10 * 1.3 = 13, 40 * 1.3 = 52, 0 * 1.3 = 0, 5 * 1.3 = 6.5 -> ceil = 7
    assert df["estimated_tokens"].tolist() == [13, 52, 0, 7, 78]


def test_documents_to_pages_dataframe_empty_list_preserves_schema() -> None:
    df = documents_to_pages_dataframe([])

    assert df.empty
    assert list(df.columns) == PAGES_COLUMNS


def test_summarize_by_document_aggregates_metrics() -> None:
    pages_df = documents_to_pages_dataframe(_sample_documents())

    summary = summarize_by_document(pages_df)

    assert len(summary) == 2
    assert summary["filename"].tolist() == ["guia_ti.pdf", "politica_rh.pdf"]

    guia_row = summary.loc[summary["filename"] == "guia_ti.pdf"].iloc[0]
    assert guia_row["total_pages"] == 2
    assert guia_row["empty_pages"] == 0
    assert guia_row["total_words"] == 65
    assert guia_row["mean_words_per_page"] == pytest.approx(32.5)
    assert guia_row["empty_page_ratio"] == pytest.approx(0.0)

    rh_row = summary.loc[summary["filename"] == "politica_rh.pdf"].iloc[0]
    assert rh_row["total_pages"] == 3
    assert rh_row["empty_pages"] == 1
    assert rh_row["empty_page_ratio"] == pytest.approx(0.3333)


def test_summarize_by_document_handles_empty_dataframe() -> None:
    empty_df = documents_to_pages_dataframe([])

    summary = summarize_by_document(empty_df)

    assert summary.empty
    assert "empty_page_ratio" in summary.columns


def test_compute_corpus_stats_calculates_numpy_metrics_accurately() -> None:
    pages_df = documents_to_pages_dataframe(_sample_documents())

    stats = compute_corpus_stats(pages_df)

    # Páginas não vazias têm contagens de palavras: [10, 40, 5, 60]
    assert stats["total_documents"] == 2
    assert stats["total_pages"] == 5
    assert stats["empty_pages"] == 1
    assert stats["non_empty_pages"] == 4
    assert stats["total_words"] == 115
    assert stats["mean_words_per_page"] == pytest.approx(28.75)
    assert stats["median_words_per_page"] == pytest.approx(25.0)
    assert stats["min_words_per_page"] == 5
    assert stats["max_words_per_page"] == 60
    assert stats["p25_words"] == pytest.approx(8.75)
    assert stats["p75_words"] == pytest.approx(45.0)
    assert stats["p95_words"] == pytest.approx(57.0)
    assert stats["mean_chars_per_page"] == pytest.approx(162.5)


def test_compute_corpus_stats_handles_empty_and_all_blank_corpus() -> None:
    empty_stats = compute_corpus_stats(documents_to_pages_dataframe([]))
    assert empty_stats["total_pages"] == 0
    assert empty_stats["mean_words_per_page"] == 0.0

    blank_doc = Document(
        document_id="blank0000001",
        filename="so_imagem.pdf",
        source_path="/tmp/so_imagem.pdf",
        category="geral",
        total_pages=1,
        non_empty_pages=0,
        total_chars=0,
        total_words=0,
        extracted_at="2026-12-13T12:00:00+00:00",
        pages=[
            PageContent(
                page_number=1,
                text="",
                char_count=0,
                word_count=0,
                is_empty=True,
            )
        ],
    )
    blank_stats = compute_corpus_stats(documents_to_pages_dataframe([blank_doc]))
    assert blank_stats["total_documents"] == 1
    assert blank_stats["total_pages"] == 1
    assert blank_stats["empty_pages"] == 1
    assert blank_stats["non_empty_pages"] == 0
    assert blank_stats["mean_words_per_page"] == 0.0


def test_flag_suspect_pages_identifies_empty_and_short_pages() -> None:
    pages_df = documents_to_pages_dataframe(_sample_documents())

    suspect = flag_suspect_pages(pages_df, min_words=10)

    assert len(suspect) == 2
    assert suspect["filename"].tolist() == ["politica_rh.pdf", "guia_ti.pdf"]
    assert suspect["page_number"].tolist() == [3, 1]
    assert suspect["reason"].tolist() == ["empty_page", "too_short"]


def test_flag_suspect_pages_rejects_negative_min_words() -> None:
    pages_df = documents_to_pages_dataframe(_sample_documents())

    with pytest.raises(ValueError, match="min_words"):
        flag_suspect_pages(pages_df, min_words=-1)


def test_export_pages_csv_writes_readable_file(tmp_path: Path) -> None:
    pages_df = documents_to_pages_dataframe(_sample_documents())
    csv_path = tmp_path / "exports" / "pages_summary.csv"

    saved_path = export_pages_csv(pages_df, csv_path)

    assert saved_path.exists()
    reloaded = pd.read_csv(saved_path)
    assert list(reloaded.columns) == PAGES_COLUMNS
    assert len(reloaded) == 5


def test_format_analysis_report_handles_empty_and_populated_corpus() -> None:
    empty_report = format_analysis_report(documents_to_pages_dataframe([]))
    assert "Nenhum documento processado" in empty_report

    populated_report = format_analysis_report(
        documents_to_pages_dataframe(_sample_documents()),
        min_words=10,
    )
    assert "Resumo Estatístico do Corpus" in populated_report
    assert "politica_rh.pdf" in populated_report
    assert "empty_page" in populated_report
    assert "too_short" in populated_report


def test_corpus_stats_single_page_has_zero_std() -> None:
    single_doc = Document(
        document_id="single000001",
        filename="unico.pdf",
        source_path="/tmp/unico.pdf",
        category="geral",
        total_pages=1,
        non_empty_pages=1,
        total_chars=120,
        total_words=20,
        extracted_at="2026-12-13T12:00:00+00:00",
        pages=[
            PageContent(
                page_number=1,
                text="conteudo de pagina unica",
                char_count=120,
                word_count=20,
                is_empty=False,
            )
        ],
    )
    pages_df = documents_to_pages_dataframe([single_doc])

    stats = compute_corpus_stats(pages_df)

    assert stats["std_words_per_page"] == 0.0
    assert stats["min_words_per_page"] == 20
    assert stats["median_words_per_page"] == 20.0
    assert stats["max_words_per_page"] == 20
    assert flag_suspect_pages(pages_df, min_words=10).empty
    assert "Nenhuma página suspeita" in format_analysis_report(pages_df, min_words=10)


def test_flag_suspect_pages_edge_cases() -> None:
    empty_suspect = flag_suspect_pages(documents_to_pages_dataframe([]))
    assert empty_suspect.empty
    assert list(empty_suspect.columns) == [*PAGES_COLUMNS, "reason"]

    pages_df = documents_to_pages_dataframe(_sample_documents())
    only_empty = flag_suspect_pages(pages_df, min_words=0)
    assert len(only_empty) == 1
    assert only_empty["reason"].tolist() == ["empty_page"]
