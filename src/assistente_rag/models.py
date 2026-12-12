"""Estruturas de dados que representam documentos e páginas processadas."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PageContent:
    """Conteúdo estruturado e métricas básicas de uma página de documento."""

    page_number: int
    text: str
    char_count: int
    word_count: int
    is_empty: bool

    def __post_init__(self) -> None:
        if self.page_number < 1:
            raise ValueError("page_number deve ser maior ou igual a 1.")
        if self.char_count < 0:
            raise ValueError("char_count não pode ser negativo.")
        if self.word_count < 0:
            raise ValueError("word_count não pode ser negativo.")

    def to_dict(self) -> dict[str, Any]:
        """Converte a página para um dicionário pronto para serialização JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageContent":
        """Reconstrói um PageContent a partir de um dicionário."""
        return cls(
            page_number=int(data["page_number"]),
            text=str(data["text"]),
            char_count=int(data["char_count"]),
            word_count=int(data["word_count"]),
            is_empty=bool(data["is_empty"]),
        )


@dataclass(frozen=True)
class Document:
    """Representação estruturada de um documento PDF processado."""

    document_id: str
    filename: str
    source_path: str
    category: str
    total_pages: int
    non_empty_pages: int
    total_chars: int
    total_words: int
    extracted_at: str
    metadata: dict[str, str] = field(default_factory=dict)
    pages: list[PageContent] = field(default_factory=list)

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
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        """Reconstrói um Document a partir de um dicionário carregado de JSON."""
        return cls(
            document_id=str(data["document_id"]),
            filename=str(data["filename"]),
            source_path=str(data["source_path"]),
            category=str(data.get("category", "geral")),
            total_pages=int(data["total_pages"]),
            non_empty_pages=int(data["non_empty_pages"]),
            total_chars=int(data["total_chars"]),
            total_words=int(data["total_words"]),
            extracted_at=str(data["extracted_at"]),
            metadata={
                str(key): str(value)
                for key, value in dict(data.get("metadata", {})).items()
            },
            pages=[PageContent.from_dict(page) for page in data.get("pages", [])],
        )


@dataclass(frozen=True)
class BatchIngestionReport:
    """Resumo da execução em lote sobre um diretório de PDFs."""

    processed_documents: list[Document]
    output_files: list[str]
    errors: dict[str, str]

    @property
    def success_count(self) -> int:
        """Quantidade de documentos processados com sucesso."""
        return len(self.processed_documents)

    @property
    def error_count(self) -> int:
        """Quantidade de arquivos que falharam durante o lote."""
        return len(self.errors)
