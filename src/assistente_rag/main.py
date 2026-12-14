"""Interface de linha de comando (CLI) do Assistente RAG."""

import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from assistente_rag.analysis.explorer import (
    documents_to_pages_dataframe,
    export_pages_csv,
    format_analysis_report,
)
from assistente_rag.exceptions import (
    AssistenteRAGError,
    FileNotFoundValidationError,
    FileValidationError,
)
from assistente_rag.ingestion.pipeline import process_directory, process_pdf
from assistente_rag.ingestion.storage import load_all_documents, save_document
from assistente_rag.ingestion.validator import DEFAULT_MAX_SIZE_MB
from assistente_rag.models import BatchIngestionReport


def _validate_category(value: str) -> str:
    """Valida e normaliza a categoria informada via CLI."""
    category = value.strip()
    if not category:
        raise argparse.ArgumentTypeError("A categoria não pode ser vazia.")
    return category


def _positive_float(value: str) -> float:
    """Valida que o valor numérico informado via CLI seja finito e maior que zero."""
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Informe um número válido.") from exc

    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("O valor deve ser finito e maior que zero.")

    return number


def _non_negative_int(value: str) -> int:
    """Valida que o valor inteiro informado via CLI seja maior ou igual a zero."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Informe um número inteiro válido.") from exc

    if number < 0:
        raise argparse.ArgumentTypeError(
            "O valor deve ser um inteiro maior ou igual a zero."
        )

    return number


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
        description=(
            "Extrai texto de um único PDF ou de um diretório de PDFs e salva os "
            "documentos estruturados em JSON. Em ingestão individual, qualquer erro "
            "interrompe a execução com código de saída 1; em lote, falhas por arquivo "
            "são isoladas, listadas no resumo em stderr e também resultam em código "
            "de saída 1 quando há ao menos um erro."
        ),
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
        type=_validate_category,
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
        type=_positive_float,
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
        type=_non_negative_int,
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
    """Executa o subcomando 'ingest' para um arquivo único ou um diretório.

    Comportamento de erros:
        - Arquivo único: falhas são propagadas para ``main()`` sem gerar relatório.
        - Diretório (lote): falhas de arquivos individuais são isoladas em
          ``report.errors``; o resumo é exibido e o código de saída é ``1`` caso
          exista ao menos um erro (ou ``0`` em caso de sucesso total).
    """
    input_path: Path = args.input
    output_dir: Path = args.output

    if not input_path.exists():
        raise FileNotFoundValidationError(
            f"Caminho de entrada não encontrado: {input_path}"
        )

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
    elif input_path.is_dir():
        report = process_directory(
            input_dir=input_path,
            output_dir=output_dir,
            category=args.category,
            recursive=args.recursive,
            max_size_mb=args.max_size_mb,
        )
    else:
        raise FileValidationError(
            f"O caminho de entrada não é um arquivo ou diretório válido: {input_path}"
        )

    _print_ingestion_summary(report, output_dir)
    return 1 if report.error_count > 0 else 0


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
