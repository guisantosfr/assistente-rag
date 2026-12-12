"""Exceções de domínio do Assistente RAG."""


class AssistenteRAGError(Exception):
    """Exceção base para todos os erros da aplicação."""


class FileValidationError(AssistenteRAGError):
    """Erro base para problemas na validação de arquivos de entrada."""


class FileNotFoundValidationError(FileValidationError):
    """Levantada quando o arquivo ou diretório informado não existe."""


class UnsupportedFileTypeError(FileValidationError):
    """Levantada quando a extensão do arquivo não é suportada (ex.: não é .pdf)."""


class EmptyFileError(FileValidationError):
    """Levantada quando o arquivo existe, mas tem 0 bytes."""


class FileTooLargeError(FileValidationError):
    """Levantada quando o arquivo ultrapassa o limite máximo configurado."""


class PDFExtractionError(AssistenteRAGError):
    """Levantada quando ocorre falha ao abrir ou extrair conteúdo de um PDF."""


class StorageError(AssistenteRAGError):
    """Levantada quando ocorre falha ao salvar ou carregar documentos processados."""
