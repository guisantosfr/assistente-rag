# Assistente RAG — Knowledge Assistant

Assistente inteligente baseado em documentos, capaz de ingerir arquivos corporativos, estruturar uma base de conhecimento e (nas próximas fases) responder perguntas fundamentadas com citações de documento e página.

Projeto desenvolvido de forma incremental como parte da jornada de qualificação em **Engenharia de Inteligência Artificial**.

---

## Status do Projeto

| Fase | Período | Foco | Status |
|---|---|---|---|
| **Fase 1** | Dez/2026 | Fundamentos de Python, extração de PDFs, JSON estruturado, Pandas/NumPy e Pytest | **Concluída** |
| Fase 2 | Jan/2027 | Machine Learning básico e módulo independente de classificação | Planejada |
| Fase 3 | Fev/2027 | Backend e API com FastAPI + persistência PostgreSQL | Planejada |
| Fase 4 | Mar/2027 | Chunking, embeddings, pgvector, busca semântica e RAG com citações | Planejada |
| Fases 5–8 | Abr–Dez/2027 | Avaliação de RAG, Docker/CI/produção, agentes e consolidação de portfólio | Planejada |

### O que está implementado na Fase 1
- Validação defensiva e descoberta determinística de arquivos PDF (`pathlib`, exceções de domínio).
- Extração de texto e metadados página por página com **PyMuPDF**, preservando numeração **1-based** e páginas vazias.
- Limpeza conservadora de texto (normalização de quebras de linha, caracteres de controle e espaços, preservando parágrafos, acentos e pontuação).
- Modelagem estruturada com `@dataclass(frozen=True)` (imutabilidade profunda com `tuple` e `MappingProxyType` e validação de tipos/invariantes), ID determinístico via **SHA-256** e persistência legível em JSON UTF-8.
- Pipeline em lote com isolamento de falhas por documento e CLI (`ingest` e `analyze`).
- Exploração e estatísticas descritivas do corpus com **Pandas** e **NumPy**, exportação em CSV e notebook opcional.
- Suíte de **204 testes automatizados** com Pytest e verificação estática/formatação com Ruff.

---

## Tecnologias

**Em uso na Fase 1:**
- **Python 3.11+** (testado em Python 3.14)
- **PyMuPDF (`pymupdf`)** — leitura e extração de texto/metadados de PDFs
- **Pandas & NumPy** — transformação tabular, agregações e estatísticas descritivas
- **Pytest & Ruff** — testes automatizados, lint e formatação
- **JupyterLab / ipykernel** *(dev)* — exploração interativa opcional

**Previstas para as próximas fases:** Scikit-learn, FastAPI, PostgreSQL, `pgvector`, modelos de embeddings/LLMs e Docker.

---

## Estrutura do Projeto

```text
assistente-rag/
├── data/
│   ├── raw/                             # PDFs de entrada (ignorado no Git)
│   └── processed/                       # JSONs e CSVs gerados (ignorado no Git)
├── docs/
│   └── fase1_arquitetura.md             # Contrato de dados, decisões técnicas e limitações
├── notebooks/
│   └── 01_exploracao_documentos.ipynb   # Exploração interativa com Pandas e NumPy
├── scripts/
│   ├── generate_sample_pdfs.py          # Gera PDFs corporativos fictícios em data/raw/
│   └── read_pdf.py                      # Exemplo didático independente (o pipeline usa ingestion/pdf_extractor.py)
├── src/
│   └── assistente_rag/
│       ├── __init__.py
│       ├── exceptions.py                # Hierarquia de exceções de domínio
│       ├── models.py                    # Dataclasses: PageContent, Document, BatchIngestionReport
│       ├── main.py                      # CLI (subcomandos: ingest e analyze)
│       ├── ingestion/
│       │   ├── validator.py             # Validação e descoberta de arquivos PDF
│       │   ├── text_cleaner.py          # Higienização textual preservando parágrafos
│       │   ├── pdf_extractor.py         # Extração com PyMuPDF (páginas 1-based)
│       │   ├── storage.py               # Hash SHA-256 e persistência/leitura JSON
│       │   └── pipeline.py              # Orquestração individual e em lote
│       └── analysis/
│           └── explorer.py              # DataFrames Pandas, estatísticas NumPy e CSV
├── tests/                               # 204 testes unitários e de fluxo CLI
└── pyproject.toml
```

> **Observação sobre `data/raw/` e `data/processed/`:** Os diretórios de dados não são versionados. Os documentos de entrada e resultados do processamento devem ser gerados ou adicionados localmente.

---

## Configuração do Ambiente

### 1. Verificar a versão do Python

É necessário ter uma versão do Python compatível com o requisito do projeto (**Python 3.11 ou superior**, conforme `requires-python = ">=3.11"` em `pyproject.toml`):

```bash
python3 --version
```

### 2. Criar e ativar o ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar o projeto e dependências de desenvolvimento

```bash
python -m pip install -e ".[dev]"
```

---

## Como Executar (Fase 1)

### 1. Gerar documentos PDF de exemplo (opcional)

Como `data/raw/` é ignorado pelo Git, você pode gerar um conjunto de PDFs corporativos fictícios para testar o pipeline localmente (ou copiar seus próprios PDFs para `data/raw/`):

```bash
# Listar os documentos disponíveis no gerador
python scripts/generate_sample_pdfs.py --list

# Gerar os PDFs em data/raw/
python scripts/generate_sample_pdfs.py --output-dir data/raw
```

### 2. Executar o pipeline de ingestão (`ingest`)

Processa todos os PDFs de `data/raw/` (ou um arquivo único) e salva os documentos estruturados em JSON em `data/processed/`:

```bash
python -m assistente_rag.main ingest \
  --input data/raw \
  --output data/processed \
  --category corporativo
```

Opções úteis:
- `--recursive` (`-r`): busca PDFs também em subpastas.
- `--max-size-mb 50`: define o limite máximo por arquivo PDF (número finito e maior que zero).
- `--input caminho/para/arquivo.pdf`: processa um único arquivo PDF.

Comportamento em caso de erros na ingestão:
- **Arquivo único:** qualquer erro de validação, extração ou escrita interrompe o comando sem gerar relatório, exibindo a mensagem em `stderr` e retornando código de saída `1`.
- **Diretório (lote):** falhas esperadas de arquivos individuais são isoladas e listadas no resumo de erros em `stderr`, sem interromper os demais arquivos; o comando retorna `0` quando todos os PDFs são processados com sucesso e `1` se houver ao menos um arquivo com erro.

### 3. Executar a análise exploratória (`analyze`)

Lê os JSONs de `data/processed/`, calcula estatísticas com **Pandas** e **NumPy**, identifica páginas vazias/curtas e opcionalmente exporta uma tabela por página em CSV:

```bash
python -m assistente_rag.main analyze \
  --input data/processed \
  --min-words 10 \
  --export-csv data/processed/pages_summary.csv
```

### 4. Explorar no Jupyter Notebook (opcional)

```bash
jupyter lab notebooks/01_exploracao_documentos.ipynb
```

---

## Exemplo da Saída Estruturada (JSON)

Cada PDF gera um arquivo `<nome>_<document_id>.json` em `data/processed/` com a estrutura abaixo:

```json
{
  "document_id": "d73e89489ab7effb97c632c8",
  "filename": "documentacao_tecnica_portal_servicos.pdf",
  "source_path": "/caminho/para/data/raw/documentacao_tecnica_portal_servicos.pdf",
  "category": "corporativo",
  "total_pages": 10,
  "non_empty_pages": 10,
  "total_chars": 5396,
  "total_words": 732,
  "extracted_at": "2026-12-13T12:48:01.977117+00:00",
  "metadata": {
    "title": "Documentação Técnica — Portal de Serviços",
    "author": "Arquitetura e Engenharia de Software"
  },
  "pages": [
    {
      "page_number": 1,
      "text": "...",
      "char_count": 467,
      "word_count": 55,
      "is_empty": false
    }
  ]
}
```

Mais detalhes sobre o contrato de dados, decisões de projeto e limitações conhecidas estão em [docs/fase1_arquitetura.md](docs/fase1_arquitetura.md).

---

## Testes e Qualidade de Código

```bash
# Executar todos os testes automatizados
pytest -v

# Verificar lint (PEP 8, imports, tipagem moderna e bugs comuns)
ruff check src tests scripts

# Verificar formatação padrão do código
ruff format --check src tests scripts
```
