"""Validação e descoberta de arquivos PDF para ingestão."""

import math
from pathlib import Path

from assistente_rag.exceptions import (
    EmptyFileError,
    FileNotFoundValidationError,
    FileTooLargeError,
    FileValidationError,
    UnsupportedFileTypeError,
)

SUPPORTED_EXTENSIONS = {".pdf"}
DEFAULT_MAX_SIZE_MB = 50.0
PDF_MAGIC_HEADER = b"%PDF-"


def validate_pdf_file(
    file_path: Path | str,
    max_size_mb: float = DEFAULT_MAX_SIZE_MB,
) -> Path:
    """Valida se o caminho aponta para um arquivo PDF legível e dentro do limite."""
    if (
        isinstance(max_size_mb, bool)
        or not isinstance(max_size_mb, (int, float))
        or not math.isfinite(max_size_mb)
        or max_size_mb <= 0
    ):
        raise ValueError("max_size_mb deve ser um número finito maior que zero.")

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundValidationError(f"Arquivo não encontrado: {path}")

    if not path.is_file():
        raise FileValidationError(f"O caminho informado não é um arquivo: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Extensão não suportada '{path.suffix}' para '{path.name}'. "
            f"Esperado: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise EmptyFileError(f"O arquivo está vazio (0 bytes): {path.name}")

    max_size_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_size_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise FileTooLargeError(
            f"Arquivo '{path.name}' ({size_mb:.2f} MB) excede o limite de "
            f"{max_size_mb:.2f} MB."
        )

    # Verificação preliminar do cabeçalho mágico; a abertura via PyMuPDF continua
    # sendo necessária para validar a integridade estrutural do PDF.
    try:
        with path.open("rb") as file_obj:
            signature = file_obj.read(len(PDF_MAGIC_HEADER))
    except OSError as exc:
        raise FileValidationError(
            f"Não foi possível ler o arquivo '{path.name}': {exc}"
        ) from exc

    if signature != PDF_MAGIC_HEADER:
        raise UnsupportedFileTypeError(
            f"O conteúdo do arquivo '{path.name}' não corresponde a um PDF."
        )

    return path.resolve()


def discover_pdf_files(
    directory: Path | str,
    recursive: bool = False,
) -> list[Path]:
    """Lista arquivos PDF em um diretório em ordem determinística."""
    dir_path = Path(directory)

    if not dir_path.exists():
        raise FileNotFoundValidationError(f"Diretório não encontrado: {dir_path}")

    if not dir_path.is_dir():
        raise FileValidationError(f"O caminho informado não é um diretório: {dir_path}")

    iterator = dir_path.rglob("*") if recursive else dir_path.iterdir()
    pdf_files = [
        item.resolve()
        for item in iterator
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(pdf_files)
