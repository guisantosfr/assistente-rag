"""Testes unitários para modelos estruturados e persistência em JSON."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from assistente_rag.exceptions import StorageError
from assistente_rag.ingestion.storage import (
    compute_file_id,
    load_all_documents,
    load_document,
    save_document,
)
from assistente_rag.models import BatchIngestionReport, Document, PageContent


def _build_sample_document(
    document_id: str = "abc123def456",
    filename: str = "politica_rh.pdf",
) -> Document:
    pages = [
        PageContent(
            page_number=1,
            text="Solicitação de férias com antecedência mínima de 30 dias.",
            char_count=57,
            word_count=9,
            is_empty=False,
        ),
        PageContent(
            page_number=2,
            text="",
            char_count=0,
            word_count=0,
            is_empty=True,
        ),
    ]
    return Document(
        document_id=document_id,
        filename=filename,
        source_path=f"/tmp/{filename}",
        category="rh",
        total_pages=2,
        non_empty_pages=1,
        total_chars=57,
        total_words=9,
        extracted_at="2026-12-12T12:00:00+00:00",
        metadata={"title": "Política de RH", "author": "Departamento de RH"},
        pages=pages,
    )


def test_page_content_rejects_invalid_invariants() -> None:
    with pytest.raises(ValueError, match="page_number"):
        PageContent(
            page_number=0,
            text="texto",
            char_count=5,
            word_count=1,
            is_empty=False,
        )

    with pytest.raises(ValueError, match="char_count"):
        PageContent(
            page_number=1,
            text="",
            char_count=-1,
            word_count=0,
            is_empty=True,
        )

    with pytest.raises(ValueError, match="word_count"):
        PageContent(
            page_number=1,
            text="",
            char_count=0,
            word_count=-2,
            is_empty=True,
        )


def test_document_round_trip_dict_serialization() -> None:
    original = _build_sample_document()

    serialized = original.to_dict()
    restored = Document.from_dict(serialized)

    assert restored == original


def test_batch_ingestion_report_counts() -> None:
    doc = _build_sample_document()
    report = BatchIngestionReport(
        processed_documents=[doc],
        output_files=["data/processed/politica_rh_abc123def456.json"],
        errors={"corrompido.pdf": "Falha ao extrair texto"},
    )

    assert report.success_count == 1
    assert report.error_count == 1


def test_compute_file_id_is_deterministic_and_content_based(tmp_path: Path) -> None:
    file_a = tmp_path / "original.pdf"
    file_b = tmp_path / "copia_renomeada.pdf"
    file_c = tmp_path / "diferente.pdf"

    file_a.write_bytes(b"conteudo-identico-123")
    file_b.write_bytes(b"conteudo-identico-123")
    file_c.write_bytes(b"outro-conteudo-456")

    id_a = compute_file_id(file_a)
    id_b = compute_file_id(file_b)
    id_c = compute_file_id(file_c)

    assert len(id_a) == 12
    assert id_a == id_b
    assert id_a != id_c


@pytest.mark.parametrize("invalid_length", [0, -5, 65])
def test_compute_file_id_rejects_invalid_length(
    tmp_path: Path, invalid_length: int
) -> None:
    sample_file = tmp_path / "doc.pdf"
    sample_file.write_bytes(b"dados")

    with pytest.raises(ValueError, match="length"):
        compute_file_id(sample_file, length=invalid_length)


def test_save_and_load_document_preserves_utf8_and_structure(tmp_path: Path) -> None:
    document = _build_sample_document()
    output_dir = tmp_path / "processed" / "subpasta"

    saved_path = save_document(document, output_dir)

    assert saved_path.exists()
    assert saved_path.name == "politica_rh_abc123def456.json"

    raw_json_text = saved_path.read_text(encoding="utf-8")
    # Garante ensure_ascii=False (acentos legíveis, sem escapes \u00e9)
    assert "Solicitação de férias" in raw_json_text
    assert "Política de RH" in raw_json_text

    loaded = load_document(saved_path)
    assert loaded == document


def test_load_document_raises_for_missing_or_invalid_json(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="não encontrado"):
        load_document(tmp_path / "inexistente.json")

    broken_json = tmp_path / "quebrado.json"
    broken_json.write_text("{json invalido", encoding="utf-8")
    with pytest.raises(StorageError, match="quebrado.json"):
        load_document(broken_json)

    incomplete_json = tmp_path / "incompleto.json"
    incomplete_json.write_text('{"filename": "so_nome.pdf"}', encoding="utf-8")
    with pytest.raises(StorageError, match="incompleto.json"):
        load_document(incomplete_json)


def test_load_all_documents_reads_sorted_jsons_and_ignores_other_files(
    tmp_path: Path,
) -> None:
    doc_b = _build_sample_document(document_id="222222222222", filename="b_manual.pdf")
    doc_a = _build_sample_document(document_id="111111111111", filename="a_guia.pdf")

    save_document(doc_b, tmp_path)
    save_document(doc_a, tmp_path)
    (tmp_path / ".gitkeep").write_text("", encoding="utf-8")
    (tmp_path / "resumo.csv").write_text("col1,col2\n1,2\n", encoding="utf-8")

    loaded = load_all_documents(tmp_path)

    assert [doc.filename for doc in loaded] == ["a_guia.pdf", "b_manual.pdf"]


def test_load_all_documents_raises_when_directory_missing(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="não existe"):
        load_all_documents(tmp_path / "nao_existe")


def test_models_are_immutable_and_from_dict_uses_defaults() -> None:
    doc = _build_sample_document()
    with pytest.raises(FrozenInstanceError):
        doc.category = "outro"  # type: ignore[misc]

    minimal = {
        "document_id": "111111111111",
        "filename": "simples.pdf",
        "source_path": "/tmp/simples.pdf",
        "total_pages": 0,
        "non_empty_pages": 0,
        "total_chars": 0,
        "total_words": 0,
        "extracted_at": "2026-12-13T12:00:00+00:00",
    }
    restored = Document.from_dict(minimal)
    assert restored.category == "geral"
    assert restored.metadata == {}
    assert restored.pages == []


def test_storage_edge_cases_filename_sanitization_and_errors(tmp_path: Path) -> None:
    special_doc = _build_sample_document(
        document_id="deadbeef1234",
        filename="Política (RH) - 2026!.pdf",
    )
    saved_special = save_document(special_doc, tmp_path)
    assert saved_special.name == "Política_RH_-_2026_deadbeef1234.json"

    symbols_only_doc = _build_sample_document(
        document_id="999999999999",
        filename="!!!.pdf",
    )
    saved_fallback = save_document(symbols_only_doc, tmp_path)
    assert saved_fallback.name == "document_999999999999.json"

    list_json = tmp_path / "lista.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(StorageError, match="objeto na raiz"):
        load_document(list_json)

    with pytest.raises(StorageError, match="hash"):
        compute_file_id(tmp_path / "nao_existe.pdf")

    with pytest.raises(StorageError, match="não é um diretório"):
        load_all_documents(list_json)

    empty_dir = tmp_path / "pasta_vazia"
    empty_dir.mkdir()
    assert load_all_documents(empty_dir) == []
