"""Exemplo didático e independente de extração de texto de PDF com PyMuPDF.

Este script tem finalidade exclusivamente educacional e exploratória, atuando de
forma isolada. No pipeline reutilizável do projeto, a extração estruturada (com
metadados normalizados/imutáveis e exceções de domínio) é realizada por
``src/assistente_rag/ingestion/pdf_extractor.py``.
"""

import pymupdf


def extract_pdf(path: str) -> list[dict]:
    pages = []

    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text")

            pages.append({"page": page_number, "content": text})

    return pages


if __name__ == "__main__":
    result = extract_pdf("data/raw/documento.pdf")

    for page in result:
        print(f"Página {page['page']}")
        print(page["content"])
