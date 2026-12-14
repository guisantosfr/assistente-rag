"""Estruturas de dados que representam documentos e páginas processadas."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import Any, Self


def _empty_mapping() -> Mapping[str, str]:
    """Retorna um mapeamento imutável vazio para valores padrão de dataclasses."""
    return MappingProxyType({})


def _require_str(value: Any, field_name: str, *, allow_empty: bool = True) -> None:
    """Garante que o valor seja str (e opcionalmente não vazio)."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} deve ser uma string (str).")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field_name} não pode ser vazio.")


def _require_int(value: Any, field_name: str) -> None:
    """Garante que o valor seja int estrito (rejeitando bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} deve ser um inteiro (int).")


def _require_bool(value: Any, field_name: str) -> None:
    """Garante que o valor seja estritamente booleano (bool)."""
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} deve ser um booleano (bool).")


def _freeze_str_mapping(value: Any, field_name: str) -> Mapping[str, str]:
    """Valida Mapping[str, str] e cria cópia defensiva imutável via MappingProxyType."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} deve ser um mapeamento (Mapping[str, str]).")

    copied: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise TypeError(
                f"Chaves e valores de {field_name} devem ser strings (str)."
            )
        copied[key] = item

    return MappingProxyType(copied)


def _validate_tuple_items(
    value: Any,
    expected_type: type[Any],
    field_name: str,
) -> None:
    """Garante que o valor seja uma tupla contendo apenas itens do tipo esperado."""
    if not isinstance(value, tuple):
        raise TypeError(f"{field_name} deve ser uma tupla (tuple).")
    for item in value:
        if not isinstance(item, expected_type):
            raise TypeError(
                f"Todos os itens de {field_name} devem ser do tipo "
                f"{expected_type.__name__}."
            )


@dataclass(frozen=True)
class PageContent:
    """Conteúdo estruturado e métricas básicas de uma página de documento."""

    page_number: int
    text: str
    char_count: int
    word_count: int
    is_empty: bool

    def __post_init__(self) -> None:
        _require_int(self.page_number, "page_number")
        _require_str(self.text, "text")
        _require_int(self.char_count, "char_count")
        _require_int(self.word_count, "word_count")
        _require_bool(self.is_empty, "is_empty")

        if self.page_number < 1:
            raise ValueError("page_number deve ser maior ou igual a 1.")
        if self.char_count < 0:
            raise ValueError("char_count não pode ser negativo.")
        if self.word_count < 0:
            raise ValueError("word_count não pode ser negativo.")

        expected_char_count = len(self.text)
        if self.char_count != expected_char_count:
            raise ValueError(
                f"char_count ({self.char_count}) deve corresponder à quantidade "
                f"de caracteres de text ({expected_char_count})."
            )

        # Mesma estratégia de text_cleaner.count_words (separação por espaços).
        expected_word_count = len(self.text.split())
        if self.word_count != expected_word_count:
            raise ValueError(
                f"word_count ({self.word_count}) deve corresponder à quantidade "
                f"de palavras de text ({expected_word_count})."
            )

        expected_is_empty = not self.text.strip()
        if self.is_empty != expected_is_empty:
            raise ValueError(
                f"is_empty ({self.is_empty}) é inconsistente com o conteúdo de "
                f"text (esperado: {expected_is_empty})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Converte a página para um dicionário pronto para serialização JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Reconstrói um PageContent validando os tipos sem coerções permissivas."""
        if not isinstance(data, Mapping):
            raise TypeError("data deve ser um mapeamento (Mapping).")

        return cls(
            page_number=data["page_number"],
            text=data["text"],
            char_count=data["char_count"],
            word_count=data["word_count"],
            is_empty=data["is_empty"],
        )


@dataclass(frozen=True)
class Document:
    """Representação estruturada e imutável de um documento PDF processado."""

    document_id: str
    filename: str
    source_path: str
    category: str
    total_pages: int
    non_empty_pages: int
    total_chars: int
    total_words: int
    extracted_at: str
    metadata: Mapping[str, str] = field(default_factory=_empty_mapping)
    pages: tuple[PageContent, ...] = ()

    def __post_init__(self) -> None:
        _require_str(self.document_id, "document_id", allow_empty=False)
        _require_str(self.filename, "filename", allow_empty=False)
        _require_str(self.source_path, "source_path", allow_empty=False)
        _require_str(self.category, "category", allow_empty=False)
        _require_str(self.extracted_at, "extracted_at", allow_empty=False)

        _require_int(self.total_pages, "total_pages")
        _require_int(self.non_empty_pages, "non_empty_pages")
        _require_int(self.total_chars, "total_chars")
        _require_int(self.total_words, "total_words")

        frozen_metadata = _freeze_str_mapping(self.metadata, "metadata")
        object.__setattr__(self, "metadata", frozen_metadata)

        _validate_tuple_items(self.pages, PageContent, "pages")

        if self.total_pages < 0:
            raise ValueError("total_pages não pode ser negativo.")
        if self.non_empty_pages < 0:
            raise ValueError("non_empty_pages não pode ser negativo.")
        if self.total_chars < 0:
            raise ValueError("total_chars não pode ser negativo.")
        if self.total_words < 0:
            raise ValueError("total_words não pode ser negativo.")

        if self.total_pages != len(self.pages):
            raise ValueError(
                f"total_pages ({self.total_pages}) deve corresponder à quantidade "
                f"de páginas armazenadas ({len(self.pages)})."
            )
        if self.non_empty_pages > self.total_pages:
            raise ValueError(
                f"non_empty_pages ({self.non_empty_pages}) não pode ser maior "
                f"que total_pages ({self.total_pages})."
            )

        expected_non_empty_pages = sum(1 for page in self.pages if not page.is_empty)
        if self.non_empty_pages != expected_non_empty_pages:
            raise ValueError(
                f"non_empty_pages ({self.non_empty_pages}) deve corresponder "
                f"à quantidade de páginas não vazias ({expected_non_empty_pages})."
            )

        expected_total_chars = sum(page.char_count for page in self.pages)
        if self.total_chars != expected_total_chars:
            raise ValueError(
                f"total_chars ({self.total_chars}) deve corresponder à soma de "
                f"char_count das páginas ({expected_total_chars})."
            )

        expected_total_words = sum(page.word_count for page in self.pages)
        if self.total_words != expected_total_words:
            raise ValueError(
                f"total_words ({self.total_words}) deve corresponder à soma de "
                f"word_count das páginas ({expected_total_words})."
            )

        expected_page_numbers = list(range(1, len(self.pages) + 1))
        actual_page_numbers = [page.page_number for page in self.pages]
        if actual_page_numbers != expected_page_numbers:
            if len(set(actual_page_numbers)) != len(actual_page_numbers):
                raise ValueError("pages não pode conter números de página duplicados.")
            raise ValueError(
                "pages deve conter páginas ordenadas em sequência contígua a partir "
                f"de 1 (esperado: {expected_page_numbers}, "
                f"obtido: {actual_page_numbers})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Converte o documento completo para um dicionário serializável em JSON."""
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "source_path": self.source_path,
            "category": self.category,
            "total_pages": self.total_pages,
            "non_empty_pages": self.non_empty_pages,
            "total_chars": self.total_chars,
            "total_words": self.total_words,
            "extracted_at": self.extracted_at,
            "metadata": dict(self.metadata),
            "pages": [page.to_dict() for page in self.pages],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Reconstrói um Document a partir de um dicionário carregado de JSON."""
        if not isinstance(data, Mapping):
            raise TypeError("data deve ser um mapeamento (Mapping).")

        raw_metadata = data.get("metadata", {})
        raw_pages = data.get("pages", ())
        if not isinstance(raw_pages, (list, tuple)):
            raise TypeError("pages deve ser uma lista ou tupla de páginas.")

        return cls(
            document_id=data["document_id"],
            filename=data["filename"],
            source_path=data["source_path"],
            category=data.get("category", "geral"),
            total_pages=data["total_pages"],
            non_empty_pages=data["non_empty_pages"],
            total_chars=data["total_chars"],
            total_words=data["total_words"],
            extracted_at=data["extracted_at"],
            metadata=raw_metadata,
            pages=tuple(PageContent.from_dict(page) for page in raw_pages),
        )


@dataclass(frozen=True)
class BatchIngestionReport:
    """Resumo imutável da execução em lote sobre um diretório de PDFs."""

    processed_documents: tuple[Document, ...]
    output_files: tuple[str, ...]
    errors: Mapping[str, str]

    def __post_init__(self) -> None:
        _validate_tuple_items(self.processed_documents, Document, "processed_documents")
        _validate_tuple_items(self.output_files, str, "output_files")
        frozen_errors = _freeze_str_mapping(self.errors, "errors")
        object.__setattr__(self, "errors", frozen_errors)

        if len(self.processed_documents) != len(self.output_files):
            raise ValueError(
                f"processed_documents ({len(self.processed_documents)}) e output_files "
                f"({len(self.output_files)}) devem ter a mesma quantidade de itens."
            )

    @property
    def success_count(self) -> int:
        """Quantidade de documentos processados com sucesso."""
        return len(self.processed_documents)

    @property
    def error_count(self) -> int:
        """Quantidade de arquivos que falharam durante o lote."""
        return len(self.errors)
