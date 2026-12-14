"""Interface de linha de comando (CLI) do Assistente RAG."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from assistente_rag.analysis.explorer import (
    documents_to_pages_dataframe,
    export_pages_csv,
    format_analysis_report,
)
from assistente_rag.exceptions import AssistenteRAGError
from assistente_rag.ingestion.pipeline import process_directory, process_pdf
from assistente_rag.ingestion.storage import load_all_documents, save_document
from assistente_rag.ingestion.validator import DEFAULT_MAX_SIZE_MB
from assistente_rag.models import BatchIngestionReport


def build_parser() -> argparse.ArgumentParser:
    """Constrói o parser de argumentos da CLI."""
    parser = argparse.ArgumentParser(
        prog="assistente-rag",
        description="Pipeline local de processamento de documentos PDF (Fase 1).",
    )
    subparsers = parser.add_subparsers(dest="command", help="Comandos disponíveis")

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Extrai texto de PDFs e salva documentos estruturados em JSON.",
    )
    ingest_parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("data/raw"),
        help="Arquivo PDF ou diretório contendo PDFs (padrão: data/raw).",
    )
    ingest_parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/processed"),
        help="Diretório de saída para os JSONs (padrão: data/processed).",
    )
    ingest_parser.add_argument(
        "-c",
        "--category",
        default="geral",
        help="Categoria atribuída aos documentos processados (padrão: geral).",
    )
    ingest_parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Procura arquivos PDF também em subdiretórios.",
    )
    ingest_parser.add_argument(
        "--max-size-mb",
        type=float,
        default=DEFAULT_MAX_SIZE_MB,
        help=f"Tamanho máximo por PDF em MB (padrão: {DEFAULT_MAX_SIZE_MB}).",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analisa documentos JSON processados com Pandas e NumPy.",
    )
    analyze_parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("data/processed"),
        help="Diretório contendo arquivos JSON processados (padrão: data/processed).",
    )
    analyze_parser.add_argument(
        "--min-words",
        type=int,
        default=10,
        help="Mínimo de palavras esperado por página não suspeita (padrão: 10).",
    )
    analyze_parser.add_argument(
        "--export-csv",
        type=Path,
        default=None,
        help="Caminho opcional para exportar a tabela de páginas em CSV.",
    )

    return parser


def _print_ingestion_summary(report: BatchIngestionReport, output_dir: Path) -> None:
    """Exibe um resumo legível da execução do pipeline de ingestão."""
    print(f"Documentos processados com sucesso: {report.success_count}")
    for doc in report.processed_documents:
        print(
            f" - {doc.filename} [{doc.document_id}]: "
            f"{doc.total_pages} páginas ({doc.non_empty_pages} com texto), "
            f"{doc.total_words} palavras"
        )

    if report.output_files:
        print(f"Arquivos JSON salvos em: {output_dir}")

    if report.errors:
        print(f"Arquivos com erro ({report.error_count}):", file=sys.stderr)
        for filename, message in report.errors.items():
            print(f" - {filename}: {message}", file=sys.stderr)


def _run_ingest(args: argparse.Namespace) -> int:
    """Executa o subcomando 'ingest' para um arquivo único ou um diretório."""
    input_path: Path = args.input
    output_dir: Path = args.output

    if input_path.is_file():
        document = process_pdf(
            input_path,
            category=args.category,
            max_size_mb=args.max_size_mb,
        )
        saved_path = save_document(document, output_dir)
        report = BatchIngestionReport(
            processed_documents=(document,),
            output_files=(str(saved_path),),
            errors={},
        )
    else:
        report = process_directory(
            input_dir=input_path,
            output_dir=output_dir,
            category=args.category,
            recursive=args.recursive,
            max_size_mb=args.max_size_mb,
        )

    _print_ingestion_summary(report, output_dir)
    return 0


def _run_analyze(args: argparse.Namespace) -> int:
    """Executa o subcomando 'analyze' sobre os documentos JSON processados."""
    documents = load_all_documents(args.input)
    pages_df = documents_to_pages_dataframe(documents)

    print(format_analysis_report(pages_df, min_words=args.min_words))

    if args.export_csv is not None:
        csv_path = export_pages_csv(pages_df, args.export_csv)
        print(f"\nResumo por página exportado em: {csv_path}")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada principal da CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "ingest":
            return _run_ingest(args)
        if args.command == "analyze":
            return _run_analyze(args)
    except (AssistenteRAGError, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
