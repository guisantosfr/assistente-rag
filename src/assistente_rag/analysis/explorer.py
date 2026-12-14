"""Exploração e transformação de documentos processados com Pandas e NumPy."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from assistente_rag.exceptions import StorageError
from assistente_rag.models import Document

PAGES_COLUMNS: tuple[str, ...] = (
    "document_id",
    "filename",
    "category",
    "page_number",
    "char_count",
    "word_count",
    "is_empty",
    "estimated_tokens",
)

DOCUMENT_SUMMARY_COLUMNS: tuple[str, ...] = (
    "document_id",
    "filename",
    "category",
    "total_pages",
    "empty_pages",
    "total_chars",
    "total_words",
    "mean_words_per_page",
    "estimated_tokens",
    "empty_page_ratio",
)

# Heurística didática para português (~1,3 token por palavra em modelos modernos)
TOKENS_PER_WORD_ESTIMATE = 1.3


def documents_to_pages_dataframe(documents: Sequence[Document]) -> pd.DataFrame:
    """Converte uma lista de Document em um DataFrame tabular (1 linha por página)."""
    rows = [
        {
            "document_id": doc.document_id,
            "filename": doc.filename,
            "category": doc.category,
            "page_number": page.page_number,
            "char_count": page.char_count,
            "word_count": page.word_count,
            "is_empty": page.is_empty,
        }
        for doc in documents
        for page in doc.pages
    ]

    if not rows:
        return pd.DataFrame(
            {
                "document_id": pd.Series(dtype="str"),
                "filename": pd.Series(dtype="str"),
                "category": pd.Series(dtype="str"),
                "page_number": pd.Series(dtype="int64"),
                "char_count": pd.Series(dtype="int64"),
                "word_count": pd.Series(dtype="int64"),
                "is_empty": pd.Series(dtype="bool"),
                "estimated_tokens": pd.Series(dtype="int64"),
            }
        )

    df = pd.DataFrame(rows)
    words_array = df["word_count"].to_numpy(dtype=float)
    estimated_tokens = np.ceil(words_array * TOKENS_PER_WORD_ESTIMATE).astype(int)

    return df.assign(estimated_tokens=estimated_tokens).loc[:, list(PAGES_COLUMNS)]


def summarize_by_document(pages_df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa métricas no nível de documento usando Pandas.

    Observação sobre consistência de métricas:
        ``mean_words_per_page`` calcula a média sobre todas as páginas do documento
        (incluindo páginas vazias), representando a densidade média do documento
        completo. Em contraste, ``compute_corpus_stats`` calcula a distribuição de
        palavras considerando somente páginas não vazias.
    """
    if pages_df.empty:
        return pd.DataFrame(columns=list(DOCUMENT_SUMMARY_COLUMNS))

    grouped = pages_df.groupby(
        ["document_id", "filename", "category"],
        as_index=False,
        sort=True,
    ).agg(
        total_pages=("page_number", "count"),
        empty_pages=("is_empty", "sum"),
        total_chars=("char_count", "sum"),
        total_words=("word_count", "sum"),
        mean_words_per_page=("word_count", "mean"),
        estimated_tokens=("estimated_tokens", "sum"),
    )

    return (
        grouped.assign(
            empty_pages=lambda df: df["empty_pages"].astype(int),
            mean_words_per_page=lambda df: df["mean_words_per_page"].round(2),
            empty_page_ratio=lambda df: (df["empty_pages"] / df["total_pages"]).round(
                4
            ),
        )
        .sort_values(by=["filename", "document_id"], ignore_index=True)
        .loc[:, list(DOCUMENT_SUMMARY_COLUMNS)]
    )


def compute_corpus_stats(pages_df: pd.DataFrame) -> dict[str, float | int]:
    """Calcula estatísticas descritivas do corpus usando operações vetorizadas NumPy.

    Interpretação das métricas retornadas:
        - ``total_documents``, ``total_pages``, ``empty_pages`` e
          ``non_empty_pages``: contagens globais considerando todas as páginas.
        - ``total_words``: soma das palavras das páginas não vazias.
        - ``mean_words_per_page``: média das páginas não vazias.
        - ``median_words_per_page``: mediana das páginas não vazias.
        - ``std_words_per_page``: desvio padrão populacional (``ddof=0``) das
          páginas não vazias.
        - ``min_words_per_page``, ``p25_words``, ``p75_words``, ``p95_words``,
          ``max_words_per_page`` e ``mean_chars_per_page``: estatísticas de
          distribuição calculadas sobre páginas não vazias.
        - ``total_estimated_tokens``: soma das estimativas de todas as páginas.
    """
    if pages_df.empty:
        return {
            "total_documents": 0,
            "total_pages": 0,
            "empty_pages": 0,
            "non_empty_pages": 0,
            "total_words": 0,
            "total_estimated_tokens": 0,
            "mean_words_per_page": 0.0,
            "median_words_per_page": 0.0,
            "std_words_per_page": 0.0,
            "min_words_per_page": 0,
            "p25_words": 0.0,
            "p75_words": 0.0,
            "p95_words": 0.0,
            "max_words_per_page": 0,
            "mean_chars_per_page": 0.0,
        }

    total_documents = int(pages_df["document_id"].nunique())
    total_pages = int(len(pages_df))
    empty_pages = int(pages_df["is_empty"].sum())
    non_empty_pages = total_pages - empty_pages

    non_empty_df = pages_df.loc[~pages_df["is_empty"]]
    words = non_empty_df["word_count"].to_numpy(dtype=float)
    chars = non_empty_df["char_count"].to_numpy(dtype=float)
    tokens = pages_df["estimated_tokens"].to_numpy(dtype=int)

    if words.size == 0:
        return {
            "total_documents": total_documents,
            "total_pages": total_pages,
            "empty_pages": empty_pages,
            "non_empty_pages": 0,
            "total_words": 0,
            "total_estimated_tokens": int(np.sum(tokens)),
            "mean_words_per_page": 0.0,
            "median_words_per_page": 0.0,
            "std_words_per_page": 0.0,
            "min_words_per_page": 0,
            "p25_words": 0.0,
            "p75_words": 0.0,
            "p95_words": 0.0,
            "max_words_per_page": 0,
            "mean_chars_per_page": 0.0,
        }

    p25, p75, p95 = np.percentile(words, [25, 75, 95])

    return {
        "total_documents": total_documents,
        "total_pages": total_pages,
        "empty_pages": empty_pages,
        "non_empty_pages": non_empty_pages,
        "total_words": int(np.sum(words)),
        "total_estimated_tokens": int(np.sum(tokens)),
        "mean_words_per_page": round(float(np.mean(words)), 2),
        "median_words_per_page": round(float(np.median(words)), 2),
        "std_words_per_page": round(float(np.std(words)), 2),
        "min_words_per_page": int(np.min(words)),
        "p25_words": round(float(p25), 2),
        "p75_words": round(float(p75), 2),
        "p95_words": round(float(p95), 2),
        "max_words_per_page": int(np.max(words)),
        "mean_chars_per_page": round(float(np.mean(chars)), 2),
    }


def flag_suspect_pages(pages_df: pd.DataFrame, min_words: int = 10) -> pd.DataFrame:
    """Identifica páginas vazias ou muito curtas (possíveis capas ou scans sem OCR)."""
    if isinstance(min_words, bool) or not isinstance(min_words, int):
        raise TypeError("min_words deve ser um inteiro.")
    if min_words < 0:
        raise ValueError("min_words não pode ser negativo.")

    result_columns = [*PAGES_COLUMNS, "reason"]
    if pages_df.empty:
        return pd.DataFrame(columns=result_columns)

    mask = pages_df["is_empty"] | (pages_df["word_count"] < min_words)
    suspect = pages_df.loc[mask].copy()

    if suspect.empty:
        return pd.DataFrame(columns=result_columns)

    reasons = np.where(suspect["is_empty"].to_numpy(), "empty_page", "too_short")
    return suspect.assign(reason=reasons).loc[:, result_columns].reset_index(drop=True)


def export_pages_csv(pages_df: pd.DataFrame, output_csv: Path | str) -> Path:
    """Exporta a tabela por página para um arquivo CSV UTF-8."""
    output_path = Path(output_csv)

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pages_df.to_csv(output_path, index=False, encoding="utf-8")
    except OSError as exc:
        raise StorageError(
            f"Falha ao exportar resumo CSV em '{output_path}': {exc}"
        ) from exc

    return output_path.resolve()


def format_analysis_report(pages_df: pd.DataFrame, min_words: int = 10) -> str:
    """Formata um relatório textual de exploração do corpus para exibição na CLI."""
    stats = compute_corpus_stats(pages_df)

    if stats["total_pages"] == 0:
        return "Nenhum documento processado encontrado para análise."

    summary_df = summarize_by_document(pages_df)
    suspect_df = flag_suspect_pages(pages_df, min_words=min_words)

    lines = [
        "=== Resumo Estatístico do Corpus (Pandas + NumPy) ===",
        f"Documentos analisados:    {stats['total_documents']}",
        f"Total de páginas:         {stats['total_pages']} "
        f"({stats['non_empty_pages']} com texto, {stats['empty_pages']} vazias)",
        f"Total de palavras:        {stats['total_words']} "
        f"(~{stats['total_estimated_tokens']} tokens estimados)",
        "",
        "Distribuição de palavras por página não vazia:",
        f"  Média: {stats['mean_words_per_page']} | "
        f"Mediana: {stats['median_words_per_page']} | "
        f"Desvio padrão: {stats['std_words_per_page']}",
        f"  Mín: {stats['min_words_per_page']} | "
        f"P25: {stats['p25_words']} | "
        f"P75: {stats['p75_words']} | "
        f"P95: {stats['p95_words']} | "
        f"Máx: {stats['max_words_per_page']}",
        f"  Média de caracteres/página: {stats['mean_chars_per_page']}",
        "",
        "=== Resumo por Documento ===",
        summary_df[
            [
                "filename",
                "total_pages",
                "empty_pages",
                "total_words",
                "mean_words_per_page",
                "estimated_tokens",
            ]
        ].to_string(index=False),
    ]

    if suspect_df.empty:
        lines.extend(
            [
                "",
                f"=== Páginas Suspeitas (vazias ou < {min_words} palavras) ===",
                "Nenhuma página suspeita encontrada.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                f"=== Páginas Suspeitas (vazias ou < {min_words} palavras): "
                f"{len(suspect_df)} ===",
                suspect_df[
                    ["filename", "page_number", "word_count", "reason"]
                ].to_string(index=False),
            ]
        )

    return "\n".join(lines)
