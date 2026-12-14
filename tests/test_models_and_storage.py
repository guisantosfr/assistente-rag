"""Testes unitários para modelos estruturados e persistência em JSON."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from assistente_rag.exceptions import StorageError
from assistente_rag.ingestion.storage import (
    compute_file_id,
    load_all_documents,
    load_document,
    save_document,
)
from assistente_rag.ingestion.text_cleaner import count_words
from assistente_rag.models import BatchIngestionReport, Document, PageContent


def _build_sample_document(
    document_id: str = "abc123def456",
    filename: str = "politica_rh.pdf",
) -> Document:
    pages = (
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
    )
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
        processed_documents=(doc,),
        output_files=("data/processed/politica_rh_abc123def456.json",),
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

    assert len(id_a) == 24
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
    assert restored.pages == ()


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


def test_page_content_validates_consistency_with_text_and_word_count() -> None:
    sample_text = "Política de férias:\n\nAntecedência mínima de 30 dias."
    page = PageContent(
        page_number=1,
        text=sample_text,
        char_count=len(sample_text),
        word_count=count_words(sample_text),
        is_empty=False,
    )
    assert page.word_count == 8

    whitespace_page = PageContent(
        page_number=2,
        text="   \t\n",
        char_count=5,
        word_count=0,
        is_empty=True,
    )
    assert whitespace_page.is_empty is True

    with pytest.raises(ValueError, match="char_count"):
        PageContent(
            page_number=1,
            text="abc",
            char_count=4,
            word_count=1,
            is_empty=False,
        )

    with pytest.raises(ValueError, match="word_count"):
        PageContent(
            page_number=1,
            text="duas palavras",
            char_count=13,
            word_count=3,
            is_empty=False,
        )

    with pytest.raises(ValueError, match="is_empty"):
        PageContent(
            page_number=1,
            text="",
            char_count=0,
            word_count=0,
            is_empty=False,
        )

    with pytest.raises(ValueError, match="is_empty"):
        PageContent(
            page_number=1,
            text="texto",
            char_count=5,
            word_count=1,
            is_empty=True,
        )

    with pytest.raises(ValueError, match="is_empty"):
        PageContent(
            page_number=1,
            text="   ",
            char_count=3,
            word_count=0,
            is_empty=False,
        )


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("page_number", "1"),
        ("page_number", 1.0),
        ("page_number", True),
        ("text", 123),
        ("text", None),
        ("char_count", "5"),
        ("char_count", False),
        ("word_count", "1"),
        ("word_count", True),
        ("is_empty", "false"),
        ("is_empty", 0),
        ("is_empty", None),
    ],
)
def test_page_content_rejects_invalid_primitive_types(
    field_name: str, bad_value: Any
) -> None:
    kwargs: dict[str, Any] = {
        "page_number": 1,
        "text": "texto",
        "char_count": 5,
        "word_count": 1,
        "is_empty": False,
    }
    kwargs[field_name] = bad_value

    with pytest.raises(TypeError, match=field_name):
        PageContent(**kwargs)


def test_page_content_from_dict_rejects_permissive_coercions() -> None:
    with pytest.raises(TypeError, match="mapeamento"):
        PageContent.from_dict(["nao", "e", "dict"])  # type: ignore[arg-type]

    invalid_payloads: list[dict[str, Any]] = [
        {
            "page_number": "1",
            "text": "ok",
            "char_count": 2,
            "word_count": 1,
            "is_empty": False,
        },
        {
            "page_number": True,
            "text": "ok",
            "char_count": 2,
            "word_count": 1,
            "is_empty": False,
        },
        {
            "page_number": 1,
            "text": 123,
            "char_count": 3,
            "word_count": 1,
            "is_empty": False,
        },
        {
            "page_number": 1,
            "text": "ok",
            "char_count": 2,
            "word_count": 1,
            "is_empty": "false",
        },
        {
            "page_number": 1,
            "text": "",
            "char_count": 0,
            "word_count": 0,
            "is_empty": 1,
        },
    ]

    for payload in invalid_payloads:
        with pytest.raises(TypeError):
            PageContent.from_dict(payload)


def test_document_enforces_deep_immutability() -> None:
    raw_metadata = {"title": "Manual Interno"}
    page = PageContent(
        page_number=1,
        text="Conteúdo",
        char_count=8,
        word_count=1,
        is_empty=False,
    )
    doc = Document(
        document_id="abc123def456",
        filename="manual.pdf",
        source_path="/tmp/manual.pdf",
        category="ti",
        total_pages=1,
        non_empty_pages=1,
        total_chars=8,
        total_words=1,
        extracted_at="2026-12-14T12:00:00+00:00",
        metadata=raw_metadata,
        pages=(page,),
    )

    assert isinstance(doc.metadata, MappingProxyType)
    assert isinstance(doc.pages, tuple)

    with pytest.raises(TypeError):
        doc.metadata["title"] = "Alterado"  # type: ignore[index]

    # Mutar o dicionário original não pode alterar o estado interno do Document
    raw_metadata["title"] = "Alterado Externamente"
    assert doc.metadata["title"] == "Manual Interno"


@pytest.mark.parametrize(
    ("overrides", "expected_match"),
    [
        ({"document_id": ""}, "document_id"),
        ({"document_id": "   "}, "document_id"),
        ({"filename": ""}, "filename"),
        ({"filename": "   "}, "filename"),
        ({"source_path": ""}, "source_path"),
        ({"category": "  "}, "category"),
        ({"extracted_at": ""}, "extracted_at"),
        ({"total_pages": -1}, "total_pages"),
        ({"non_empty_pages": -1}, "non_empty_pages"),
        ({"total_chars": -1}, "total_chars"),
        ({"total_words": -1}, "total_words"),
        ({"total_pages": 3}, "total_pages"),
        ({"non_empty_pages": 3}, "non_empty_pages"),
        ({"non_empty_pages": 2}, "non_empty_pages"),
        ({"total_chars": 999}, "total_chars"),
        ({"total_words": 999}, "total_words"),
    ],
)
def test_document_rejects_inconsistent_invariants(
    overrides: dict[str, Any], expected_match: str
) -> None:
    base_kwargs: dict[str, Any] = {
        "document_id": "abc123def456",
        "filename": "politica.pdf",
        "source_path": "/tmp/politica.pdf",
        "category": "rh",
        "total_pages": 2,
        "non_empty_pages": 1,
        "total_chars": 5,
        "total_words": 1,
        "extracted_at": "2026-12-14T12:00:00+00:00",
        "metadata": {"title": "Política"},
        "pages": (
            PageContent(
                page_number=1,
                text="texto",
                char_count=5,
                word_count=1,
                is_empty=False,
            ),
            PageContent(
                page_number=2,
                text="",
                char_count=0,
                word_count=0,
                is_empty=True,
            ),
        ),
    }
    base_kwargs.update(overrides)

    with pytest.raises(ValueError, match=expected_match):
        Document(**base_kwargs)


def test_document_rejects_duplicate_page_numbers() -> None:
    duplicated_pages = (
        PageContent(
            page_number=1,
            text="um",
            char_count=2,
            word_count=1,
            is_empty=False,
        ),
        PageContent(
            page_number=1,
            text="dois",
            char_count=4,
            word_count=1,
            is_empty=False,
        ),
    )

    with pytest.raises(ValueError, match="duplicados"):
        Document(
            document_id="abc123def456",
            filename="duplicado.pdf",
            source_path="/tmp/duplicado.pdf",
            category="geral",
            total_pages=2,
            non_empty_pages=2,
            total_chars=6,
            total_words=2,
            extracted_at="2026-12-14T12:00:00+00:00",
            pages=duplicated_pages,
        )


@pytest.mark.parametrize(
    ("overrides", "expected_match"),
    [
        ({"document_id": 123}, "document_id"),
        ({"filename": None}, "filename"),
        ({"total_pages": "0"}, "total_pages"),
        ({"total_pages": False}, "total_pages"),
        ({"non_empty_pages": False}, "non_empty_pages"),
        ({"total_chars": 0.0}, "total_chars"),
        ({"total_words": True}, "total_words"),
        ({"metadata": [("title", "x")]}, "metadata"),
        ({"metadata": {"title": 123}}, "metadata"),
        ({"metadata": {1: "valor"}}, "metadata"),
        ({"pages": []}, "pages"),
        ({"pages": ("nao-e-pagina",)}, "pages"),
    ],
)
def test_document_rejects_invalid_types(
    overrides: dict[str, Any], expected_match: str
) -> None:
    base_kwargs: dict[str, Any] = {
        "document_id": "abc123def456",
        "filename": "vazio.pdf",
        "source_path": "/tmp/vazio.pdf",
        "category": "geral",
        "total_pages": 0,
        "non_empty_pages": 0,
        "total_chars": 0,
        "total_words": 0,
        "extracted_at": "2026-12-14T12:00:00+00:00",
        "metadata": {},
        "pages": (),
    }
    base_kwargs.update(overrides)

    with pytest.raises(TypeError, match=expected_match):
        Document(**base_kwargs)


def test_document_from_dict_rejects_permissive_types_and_storage_wraps_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="mapeamento"):
        Document.from_dict(["invalido"])  # type: ignore[arg-type]

    valid = _build_sample_document().to_dict()

    bad_bool_page = dict(valid)
    bad_bool_page["pages"] = [
        {**valid["pages"][0], "is_empty": "false"},
        valid["pages"][1],
    ]
    with pytest.raises(TypeError, match="is_empty"):
        Document.from_dict(bad_bool_page)

    bad_metadata = {**valid, "metadata": {"title": None}}
    with pytest.raises(TypeError, match="metadata"):
        Document.from_dict(bad_metadata)

    bad_pages_type = {**valid, "pages": "nao-e-lista"}
    with pytest.raises(TypeError, match="pages"):
        Document.from_dict(bad_pages_type)

    bad_total_pages = {**valid, "total_pages": "2"}
    with pytest.raises(TypeError, match="total_pages"):
        Document.from_dict(bad_total_pages)

    invalid_types_json = tmp_path / "tipos_invalidos.json"
    invalid_types_json.write_text(
        '{"document_id": "abc123", "filename": "a.pdf", "source_path": "/a.pdf", '
        '"total_pages": 1, "non_empty_pages": 1, "total_chars": 2, "total_words": 1, '
        '"extracted_at": "2026-12-14T12:00:00+00:00", '
        '"pages": [{"page_number": 1, "text": "oi", "char_count": 2, '
        '"word_count": 1, "is_empty": "false"}]}',
        encoding="utf-8",
    )
    with pytest.raises(StorageError, match="tipos_invalidos.json"):
        load_document(invalid_types_json)


def test_batch_ingestion_report_enforces_deep_immutability_and_types() -> None:
    doc = _build_sample_document()
    raw_errors = {"falha.pdf": "Arquivo corrompido"}
    report = BatchIngestionReport(
        processed_documents=(doc,),
        output_files=("data/processed/politica_rh_abc123def456.json",),
        errors=raw_errors,
    )

    assert isinstance(report.processed_documents, tuple)
    assert isinstance(report.output_files, tuple)
    assert isinstance(report.errors, MappingProxyType)

    with pytest.raises(TypeError):
        report.errors["novo.pdf"] = "erro"  # type: ignore[index]

    raw_errors["falha.pdf"] = "Modificado externamente"
    assert report.errors["falha.pdf"] == "Arquivo corrompido"

    with pytest.raises(TypeError, match="processed_documents"):
        BatchIngestionReport(
            processed_documents=[doc],  # type: ignore[arg-type]
            output_files=("saida.json",),
            errors={},
        )

    with pytest.raises(TypeError, match="output_files"):
        BatchIngestionReport(
            processed_documents=(doc,),
            output_files=["saida.json"],  # type: ignore[arg-type]
            errors={},
        )

    with pytest.raises(TypeError, match="errors"):
        BatchIngestionReport(
            processed_documents=(doc,),
            output_files=("saida.json",),
            errors={"a.pdf": 123},  # type: ignore[dict-item]
        )


@pytest.mark.parametrize("bad_chunk_size", [True, False, "8192", 1.5, None])
def test_compute_file_id_rejects_non_int_chunk_size(
    tmp_path: Path, bad_chunk_size: Any
) -> None:
    sample_file = tmp_path / "doc.pdf"
    sample_file.write_bytes(b"dados")

    with pytest.raises(TypeError, match="chunk_size"):
        compute_file_id(sample_file, chunk_size=bad_chunk_size)


@pytest.mark.parametrize("bad_chunk_size", [0, -1, -8192])
def test_compute_file_id_rejects_non_positive_chunk_size(
    tmp_path: Path, bad_chunk_size: int
) -> None:
    sample_file = tmp_path / "doc.pdf"
    sample_file.write_bytes(b"dados")

    with pytest.raises(ValueError, match="chunk_size"):
        compute_file_id(sample_file, chunk_size=bad_chunk_size)


@pytest.mark.parametrize("bad_length", [True, False, "24", 12.0])
def test_compute_file_id_rejects_non_int_length(
    tmp_path: Path, bad_length: Any
) -> None:
    sample_file = tmp_path / "doc.pdf"
    sample_file.write_bytes(b"dados")

    with pytest.raises(TypeError, match="length"):
        compute_file_id(sample_file, length=bad_length)


@pytest.mark.parametrize(
    "invalid_doc_id",
    [
        "abc123",
        "../etc/passwd",
        "deadbeef1234/../../evil",
        "DEADBEEF1234",
        "zzzzzzzzzzzz",
        "a" * 65,
    ],
)
def test_save_document_rejects_invalid_document_id(
    tmp_path: Path, invalid_doc_id: str
) -> None:
    doc = _build_sample_document(document_id=invalid_doc_id)
    output_dir = tmp_path / "nao_deve_ser_criado"

    with pytest.raises(StorageError, match="Identificador de documento inválido"):
        save_document(doc, output_dir)

    assert not output_dir.exists()


def test_save_document_writes_atomically_and_cleans_up_temp_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    doc = _build_sample_document(document_id="a" * 24)
    saved_path = save_document(doc, tmp_path)

    assert saved_path.exists()
    assert list(tmp_path.glob("*.tmp")) == []
    original_content = saved_path.read_text(encoding="utf-8")

    def _fail_replace(self: Path, target: Path) -> Path:
        raise OSError("falha simulada no replace atômico")

    monkeypatch.setattr(Path, "replace", _fail_replace)

    updated_doc = _build_sample_document(
        document_id="a" * 24,
        filename=doc.filename,
    )
    with pytest.raises(StorageError, match="Falha ao salvar documento"):
        save_document(updated_doc, tmp_path)

    assert list(tmp_path.glob("*.tmp")) == []
    assert saved_path.read_text(encoding="utf-8") == original_content


@pytest.mark.parametrize(
    "invalid_sequence",
    [
        (2, 1),
        (1, 3),
        (2, 3),
    ],
)
def test_document_rejects_out_of_order_or_incomplete_page_sequences(
    invalid_sequence: tuple[int, int],
) -> None:
    pages = (
        PageContent(
            page_number=invalid_sequence[0],
            text="um",
            char_count=2,
            word_count=1,
            is_empty=False,
        ),
        PageContent(
            page_number=invalid_sequence[1],
            text="dois",
            char_count=4,
            word_count=1,
            is_empty=False,
        ),
    )

    with pytest.raises(ValueError, match="sequência contígua"):
        Document(
            document_id="abc123def456",
            filename="fora_de_ordem.pdf",
            source_path="/tmp/fora_de_ordem.pdf",
            category="geral",
            total_pages=2,
            non_empty_pages=2,
            total_chars=6,
            total_words=2,
            extracted_at="2026-12-14T12:00:00+00:00",
            pages=pages,
        )


def test_batch_ingestion_report_rejects_mismatched_documents_and_output_files() -> None:
    doc = _build_sample_document()

    with pytest.raises(ValueError, match="mesma quantidade"):
        BatchIngestionReport(
            processed_documents=(doc,),
            output_files=(),
            errors={},
        )

    with pytest.raises(ValueError, match="mesma quantidade"):
        BatchIngestionReport(
            processed_documents=(),
            output_files=("data/processed/politica_rh_abc123def456.json",),
            errors={},
        )

    with pytest.raises(ValueError, match="mesma quantidade"):
        BatchIngestionReport(
            processed_documents=(doc,),
            output_files=("saida1.json", "saida2.json"),
            errors={},
        )
