"""Testes unitários para o gerador de PDFs de exemplo em scripts/."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from assistente_rag.ingestion.pipeline import process_pdf


def _load_generator_module() -> ModuleType:
    """Carrega scripts/generate_sample_pdfs.py sem alterar sys.path."""
    script_path = (
        Path(__file__).resolve().parent.parent / "scripts" / "generate_sample_pdfs.py"
    )
    spec = importlib.util.spec_from_file_location("generate_sample_pdfs", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gen = _load_generator_module()


def test_generate_sample_pdfs_creates_complete_valid_corpus(tmp_path: Path) -> None:
    generated = gen.generate_sample_pdfs(output_dir=tmp_path)

    assert len(generated) == len(gen.DOCUMENTS)
    assert list(tmp_path.glob("*.tmp")) == []

    for pdf_path, spec_doc in zip(generated, gen.DOCUMENTS, strict=True):
        assert pdf_path.exists()
        processed = process_pdf(pdf_path, category="corporativo")
        full_text = "\n".join(page.text for page in processed.pages)

        assert processed.non_empty_pages == processed.total_pages
        for section in spec_doc.sections:
            for paragraph in section.paragraphs:
                # Confirma que os parágrafos não foram perdidos ou truncados.
                snippet = paragraph.split()[0]
                assert snippet in full_text
            for bullet in section.bullets:
                snippet = bullet.split()[0]
                assert snippet in full_text


def test_insert_block_paginates_long_section_and_document_control_without_loss(
    tmp_path: Path,
) -> None:
    long_paragraphs = tuple(
        f"PARAGRAFO_{idx:03d}: Conteúdo extenso para validar paginação automática "
        f"contínua em múltiplas páginas sem perda de texto na iteração {idx}."
        for idx in range(1, 61)
    )
    long_control = " ".join(
        f"CONTROLE_{idx:03d} registro detalhado de revisão documental."
        for idx in range(1, 140)
    )

    doc_spec = gen.Document(
        filename="documento_extenso.pdf",
        title="Documento Extenso de Teste",
        document_type="Manual",
        code="TEST-LONG-001",
        version="1.0",
        owner="Engenharia de IA",
        approver="Arquitetura",
        classification="Uso interno",
        published="14/12/2026",
        review="14/12/2027",
        purpose=long_control,
        scope="Teste automatizado de quebra de página.",
        sections=(
            gen.Section(
                "1. Seção extensa",
                long_paragraphs,
                ("Item final de validação do bloco de bullets.",),
            ),
        ),
    )

    pdf_path = gen.generate_sample_pdfs(output_dir=tmp_path, documents=(doc_spec,))[0]
    processed = process_pdf(pdf_path)
    full_text = "\n".join(page.text for page in processed.pages)

    # Capa + controle (>=2 páginas) + seção extensa (>=3 páginas)
    assert processed.total_pages >= 6
    assert "CONTROLE_001" in full_text
    assert "CONTROLE_139" in full_text
    assert "PARAGRAFO_001" in full_text
    assert "PARAGRAFO_030" in full_text
    assert "PARAGRAFO_060" in full_text
    assert "Item final de validação do bloco de bullets." in full_text


@pytest.mark.parametrize(
    "bad_filename",
    [
        "",
        "   ",
        ".",
        "..",
        "../fora.pdf",
        "/tmp/absoluto.pdf",
        "subpasta/arquivo.pdf",
        "subpasta\\arquivo.pdf",
        "nao_pdf.txt",
    ],
)
def test_generate_sample_pdfs_rejects_invalid_output_filenames(
    tmp_path: Path, bad_filename: str
) -> None:
    doc_spec = gen.Document(
        filename=bad_filename,
        title="Teste",
        document_type="Manual",
        code="TEST-001",
        version="1.0",
        owner="Equipe",
        approver="Diretoria",
        classification="Uso interno",
        published="14/12/2026",
        review="14/12/2027",
        purpose="Objetivo",
        scope="Escopo",
        sections=(gen.Section("1. Seção", ("Texto.",)),),
    )
    output_dir = tmp_path / "nao_deve_ser_criado"

    with pytest.raises(ValueError, match="Nome de arquivo de saída inválido"):
        gen.generate_sample_pdfs(output_dir=output_dir, documents=(doc_spec,))

    assert not output_dir.exists()


def test_create_pdf_writes_atomically_and_cleans_up_temp_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc_spec = gen.Document(
        filename="atomico.pdf",
        title="Teste Atômico",
        document_type="Manual",
        code="TEST-ATOM-001",
        version="1.0",
        owner="Equipe",
        approver="Diretoria",
        classification="Uso interno",
        published="14/12/2026",
        review="14/12/2027",
        purpose="Objetivo",
        scope="Escopo",
        sections=(gen.Section("1. Seção", ("Conteúdo inicial.",)),),
    )
    target = tmp_path / "atomico.pdf"
    gen.create_pdf(target, doc_spec)

    assert target.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    original_bytes = target.read_bytes()

    def _fail_replace(self: Path, dest: Path) -> Path:
        raise OSError("falha simulada ao substituir PDF")

    monkeypatch.setattr(Path, "replace", _fail_replace)

    with pytest.raises(OSError, match="falha simulada"):
        gen.create_pdf(target, doc_spec)

    assert list(tmp_path.glob("*.tmp")) == []
    assert target.read_bytes() == original_bytes


def test_section_rejects_plain_string_instead_of_tuple() -> None:
    with pytest.raises(TypeError, match="paragraphs"):
        gen.Section("1. Erro de vírgula", "texto solto")  # type: ignore[arg-type]
