"""Funções de limpeza e normalização básica de texto extraído de PDFs."""

import re

# Remove caracteres de controle invisíveis, preservando \n e \t
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Colapsa espaços comuns, tabs e espaços não-quebráveis (\u00a0) na mesma linha
HORIZONTAL_SPACES_RE = re.compile(r"[ \t\u00a0]+")
# Colapsa 3 ou mais quebras de linha consecutivas em uma quebra de parágrafo (\n\n)
EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_page_text(raw_text: str) -> str:
    """Normaliza o texto de uma página preservando estrutura de parágrafos."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text deve ser uma string (str).")
    if not raw_text:
        return ""

    # 1. Padronizar quebras de linha (Windows \r\n e Mac antigo \r -> \n)
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # 2. Remover bytes nulos e caracteres de controle invisíveis
    text = CONTROL_CHARS_RE.sub("", text)

    # 3. Normalizar espaços horizontais linha a linha e remover espaços nas pontas
    lines = [HORIZONTAL_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # 4. Evitar blocos gigantes de linhas em branco, preservando parágrafos (\n\n)
    text = EXCESS_NEWLINES_RE.sub("\n\n", text)

    return text.strip()


def count_words(text: str) -> int:
    """Conta palavras separadas por espaços em branco."""
    if not isinstance(text, str):
        raise TypeError("text deve ser uma string (str).")
    if not text:
        return 0
    return len(text.split())
