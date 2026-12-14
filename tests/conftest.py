"""Fixtures compartilhadas para os testes automatizados."""

from pathlib import Path

import pymupdf
import pytest


def _write_pdf(
    path: Path,
    pages: list[str],
    metadata: dict[str, str] | None = None,
    user_password: str | None = None,
) -> Path:
    """Cria um PDF temporário usando PyMuPDF para uso nos testes."""
    doc = pymupdf.open()
    try:
        if metadata:
            doc.set_metadata(metadata)

        rect = pymupdf.Rect(72, 72, 523, 770)
        for page_text in pages:
            page = doc.new_page()
            if page_text:
                page.insert_textbox(rect, page_text, fontsize=11, fontname="helv")

        if user_password:
            doc.save(
                path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=user_password,
                owner_pw="admin-secret",
            )
        else:
            doc.save(path)
    finally:
        doc.close()

    return path


@pytest.fixture
def sample_pdf_path(tmp_path: Path) -> Path:
    """Retorna o caminho para um PDF válido de 2 páginas com metadados."""
    return _write_pdf(
        path=tmp_path / "politica_teste.pdf",
        pages=[
            "Página um: Política de férias com antecedência mínima de 30 dias.",
            "Página dois: Reembolso de despesas mediante apresentação de nota fiscal.",
        ],
        metadata={
            "title": "Política de Teste",
            "author": "Equipe de RH",
        },
    )


@pytest.fixture
def pdf_with_blank_page_path(tmp_path: Path) -> Path:
    """Retorna um PDF de 2 páginas em que a segunda página está vazia."""
    return _write_pdf(
        path=tmp_path / "com_pagina_vazia.pdf",
        pages=[
            "Conteúdo textual da primeira página.",
            "",
        ],
    )


@pytest.fixture
def corrupted_pdf_path(tmp_path: Path) -> Path:
    """Retorna um arquivo com cabeçalho %PDF-, mas estrutura binária corrompida."""
    bad_file = tmp_path / "corrompido.pdf"
    bad_file.write_bytes(b"%PDF-1.4\nisto nao e um arquivo pdf valido")
    return bad_file


@pytest.fixture
def fake_pdf_path(tmp_path: Path) -> Path:
    """Retorna um arquivo com extensão .pdf cujo conteúdo não tem cabeçalho %PDF-."""
    fake_file = tmp_path / "falso.pdf"
    fake_file.write_bytes(b"texto comum disfarcado de pdf")
    return fake_file


@pytest.fixture
def encrypted_pdf_path(tmp_path: Path) -> Path:
    """Retorna um PDF protegido por senha."""
    return _write_pdf(
        path=tmp_path / "protegido.pdf",
        pages=["Conteúdo confidencial protegido por senha."],
        user_password="segredo123",
    )
