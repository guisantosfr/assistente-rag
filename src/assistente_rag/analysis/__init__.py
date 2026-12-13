"""Subpacote de exploração e análise estatística de documentos processados."""

from assistente_rag.analysis.explorer import (
    PAGES_COLUMNS,
    TOKENS_PER_WORD_ESTIMATE,
    compute_corpus_stats,
    documents_to_pages_dataframe,
    export_pages_csv,
    flag_suspect_pages,
    format_analysis_report,
    summarize_by_document,
)

__all__ = [
    "PAGES_COLUMNS",
    "TOKENS_PER_WORD_ESTIMATE",
    "compute_corpus_stats",
    "documents_to_pages_dataframe",
    "export_pages_csv",
    "flag_suspect_pages",
    "format_analysis_report",
    "summarize_by_document",
]
