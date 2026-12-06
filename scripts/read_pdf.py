
import pymupdf


def extract_pdf(path: str) -> list[dict]:
    pages = []

    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text")

            pages.append({
                "page": page_number,
                "content": text
            })

    return pages


if __name__ == "__main__":
    result = extract_pdf("data/raw/documento.pdf")

    for page in result:
        print(f"Página {page['page']}")
        print(page["content"])
