"""Persistência e leitura de documentos estruturados em JSON."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from assistente_rag.exceptions import StorageError
from assistente_rag.models import Document

DEFAULT_HASH_LENGTH = 24
DEFAULT_CHUNK_SIZE = 8192
DOCUMENT_ID_RE = re.compile(r"[0-9a-f]{12,64}")


def compute_file_id(
    file_path: Path | str,
    length: int = DEFAULT_HASH_LENGTH,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Gera um identificador determinístico a partir do hash SHA-256 do arquivo."""
    if isinstance(length, bool) or not isinstance(length, int):
        raise TypeError("length deve ser um inteiro.")
    if not 1 <= length <= 64:
        raise ValueError("length deve estar entre 1 e 64 caracteres.")

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size deve ser um inteiro.")
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero.")

    path = Path(file_path)
    hasher = hashlib.sha256()

    try:
        with path.open("rb") as file_obj:
            while chunk := file_obj.read(chunk_size):
                hasher.update(chunk)
    except OSError as exc:
        raise StorageError(
            f"Não foi possível calcular o hash de '{path.name}': {exc}"
        ) from exc

    return hasher.hexdigest()[:length]


def _sanitize_stem(filename: str) -> str:
    """Normaliza o nome base do arquivo para compor o nome do JSON de saída."""
    stem = Path(filename).stem
    sanitized = re.sub(r"[^\w\-]+", "_", stem).strip("_")
    return sanitized or "document"


def save_document(document: Document, output_dir: Path | str) -> Path:
    """Salva um Document como JSON UTF-8 em output_dir com escrita atômica."""
    if not DOCUMENT_ID_RE.fullmatch(document.document_id):
        raise StorageError(
            f"Identificador de documento inválido: '{document.document_id}'."
        )

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = _sanitize_stem(document.filename)
    output_path = target_dir / f"{stem}_{document.document_id}.json"

    temp_path: Path | None = None
    try:
        payload = json.dumps(document.to_dict(), indent=2, ensure_ascii=False)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_dir,
            prefix=f".{output_path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(f"{payload}\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
        temp_path.replace(output_path)
    except OSError as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise StorageError(
            f"Falha ao salvar documento em '{output_path}': {exc}"
        ) from exc

    return output_path.resolve()


def load_document(json_path: Path | str) -> Document:
    """Carrega um arquivo JSON de volta para uma instância de Document."""
    path = Path(json_path)

    if not path.exists():
        raise StorageError(f"Arquivo JSON não encontrado: {path}")

    try:
        raw_content = path.read_text(encoding="utf-8")
        data = json.loads(raw_content)
        if not isinstance(data, dict):
            raise ValueError("O conteúdo JSON deve ser um objeto na raiz.")
        return Document.from_dict(data)
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError) as exc:
        raise StorageError(
            f"Falha ao carregar documento JSON '{path.name}': {exc}"
        ) from exc


def load_all_documents(processed_dir: Path | str) -> list[Document]:
    """Carrega todos os documentos JSON de um diretório em ordem alfabética."""
    dir_path = Path(processed_dir)

    if not dir_path.exists():
        raise StorageError(
            f"Diretório de documentos processados não existe: {dir_path}"
        )

    if not dir_path.is_dir():
        raise StorageError(f"O caminho informado não é um diretório: {dir_path}")

    json_files = sorted(item for item in dir_path.glob("*.json") if item.is_file())
    return [load_document(json_file) for json_file in json_files]
