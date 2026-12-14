# Fase 1 — Arquitetura, Contrato de Dados e Decisões Técnicas

Este documento registra a arquitetura da **Fase 1 (Fundamentos de Python e Dados)** do **Assistente RAG**, o contrato dos dados produzidos em `data/processed/`, as justificativas das escolhas técnicas e as limitações conhecidas.

---

## 1. Fluxo de Dados da Fase 1

```mermaid
flowchart LR
    RAW["data/raw/*.pdf"] --> VAL["validator.py (Validação e descoberta)"]
    VAL --> EXT["pdf_extractor.py (PyMuPDF página a página)"]
    EXT --> CLN["text_cleaner.py (Higienização conservadora)"]
    CLN --> MOD["models.py (Document + PageContent)"]
    MOD --> STO["storage.py (SHA-256 + JSON UTF-8)"]
    STO --> PROC["data/processed/*.json"]
    PROC --> EXP["explorer.py (Pandas DataFrame + NumPy stats)"]
    EXP --> CSV["data/processed/pages_summary.csv"]
```

### Separação de Responsabilidades
- **`exceptions.py`**: define a hierarquia de erros de domínio a partir de `AssistenteRAGError`. Facilita tratamento granular na CLI e o futuro mapeamento para códigos HTTP no FastAPI (Fase 3).
- **`models.py`**: contratos de dados imutáveis (`PageContent`, `Document`, `BatchIngestionReport`) com coleções internas imutáveis (`tuple` e `MappingProxyType`), validação estrita de tipos e invariantes de consistência em `__post_init__`, e serialização explícita sem coerções permissivas (`to_dict` / `from_dict`).
- **`ingestion/`**:
  - `validator.py`: valida existência, extensão `.pdf`, cabeçalho preliminar `%PDF-`, tamanho > 0 e limite máximo finito; descobre arquivos em ordem determinística (`sorted()`).
  - `pdf_extractor.py`: isola a dependência direta do `pymupdf`, trata PDFs corrompidos ou protegidos por senha (`needs_pass`), retorna estruturas imutáveis (`tuple` e `MappingProxyType`) e preserva páginas **1-based**.
  - `text_cleaner.py`: valida tipos de entrada e remove ruído técnico (`\r\n`, caracteres de controle, `\u00a0`, excesso de espaços/linhas em branco) mantendo a estrutura de parágrafos (`\n\n`).
  - `storage.py`: gera ID determinístico via SHA-256 (24 caracteres hexadecimais por padrão, leitura em blocos de 8 KB), valida `document_id` na construção do caminho e persiste/carrega JSON UTF-8 legível com escrita atômica.
  - `pipeline.py`: compõe o fluxo para um arquivo (`process_pdf`) ou diretório (`process_directory`) com isolamento de falhas por documento.
- **`analysis/explorer.py`**: converte documentos processados em tabela analítica (*tidy data*, 1 linha por página) com Pandas, calcula estatísticas descritivas vetorizadas com NumPy, sinaliza páginas suspeitas/vazias e exporta CSV.
- **`main.py`**: camada fina de CLI (`argparse`) expondo `ingest` e `analyze`, sem misturar regra de negócio com impressão no terminal.

---

## 2. Contrato de Dados (`data/processed/`)

### 2.1. Documento JSON (`<nome_sanitizado>_<document_id>.json`)

| Campo | Tipo | Descrição | Uso em Fases Futuras |
|---|---|---|---|
| `document_id` | `str` (24 hex) | Prefixo hexadecimal de 24 caracteres do SHA-256 do PDF original (não o hash completo de 64 caracteres) | Deduplicação e chave primária (Fases 3–4) |
| `filename` | `str` | Nome original do arquivo PDF | Exibição de citações ao usuário (Fase 4) |
| `source_path` | `str` | Caminho absoluto de origem | Rastreabilidade local |
| `category` | `str` | Categoria/coleção informada na ingestão | Filtros e classificação (Fases 2–5) |
| `total_pages` | `int` | Total de páginas do PDF | Metadados e auditoria |
| `non_empty_pages` | `int` | Páginas com texto extraído | Diagnóstico de PDFs escaneados |
| `total_chars` / `total_words` | `int` | Totais de caracteres e palavras | Métricas de corpus e custos |
| `extracted_at` | `str` (ISO-8601 UTC) | Momento da extração | Versionamento/auditoria |
| `metadata` | `dict[str, str]` | Metadados embutidos no PDF (`title`, `author`, etc.), normalizados para strings; campos ausentes ou vazios podem não estar presentes no dicionário | Enriquecimento de contexto e filtros |
| `pages` | `list[object]` | Sequência completa e ordenada de páginas, de `1` até `total_pages` (sem lacunas ou duplicatas) | Origem exata para chunking e citações (Fase 4) |

Cada elemento de `pages` contém:
- `page_number` (`int >= 1`): número real da página no PDF, em sequência completa e ordenada de `1` até `total_pages`.
- `text` (`str`): texto higienizado da página.
- `char_count` (`int >= 0`) e `word_count` (`int >= 0`): métricas da página.
- `is_empty` (`bool`): `true` quando a página não possui texto extraível.

### 2.2. Resumo Tabular (`pages_summary.csv`)
Contém 1 linha por página com as colunas:
`document_id, filename, category, page_number, char_count, word_count, is_empty, estimated_tokens`.

- **`estimated_tokens`:** estimativa heurística baseada na contagem de palavras (~1,3 token por palavra em português), e não uma contagem real de tokens de um modelo específico.

---

## 3. Decisões Técnicas e Trade-offs

1. **PyMuPDF (`pymupdf`) em vez de `pypdf`:** melhor qualidade e velocidade na extração de texto em layouts corporativos, alinhado ao roadmap e com suporte nativo à evolução para extração estruturada/Markdown em fases futuras.
2. **Numeração de páginas 1-based desde a extração:** PyMuPDF itera páginas a partir de `0`, mas humanos e citações referenciam páginas a partir de `1`. Padronizar `enumerate(doc, start=1)` na entrada evita erros de *off-by-one* em todas as camadas seguintes.
3. **Limpeza conservadora de texto:** removemos apenas ruído de codificação e espaçamento, preservando maiúsculas, pontuação, acentos e quebras de parágrafo (`\n\n`). Isso preserva o sentido semântico para futuros embeddings e mantém trechos legíveis para citações.
4. **ID determinístico por conteúdo (SHA-256):** dois uploads do mesmo PDF (mesmo renomeados) produzem o mesmo `document_id`, tornando o pipeline idempotente e evitando duplicação de arquivos JSON (e, futuramente, de vetores no `pgvector`).
5. **`@dataclass(frozen=True)` em vez de Pydantic na Fase 1:** mantém zero dependências extras de validação agora e ensina fundamentos da biblioteca padrão do Python; Pydantic entrará naturalmente junto com o FastAPI na Fase 3.
6. **Lógica em `src/`, exploração em `notebooks/`:** toda transformação Pandas/NumPy vive em `src/assistente_rag/analysis/explorer.py` coberta por testes unitários, enquanto o notebook apenas importa essas funções para exploração visual.

---

## 4. Limitações Conhecidas da Fase 1

- **PDFs escaneados (somente imagem):** não há OCR nesta fase; páginas sem camada textual são preservadas com `is_empty: true` e sinalizadas pelo comando `analyze`.
- **Cabeçalhos e rodapés repetitivos:** elementos presentes em todas as páginas (ex.: nome da empresa, código do documento, `"Página N"`) ainda permanecem no texto extraído. A detecção e remoção de cabeçalhos/rodapés pode ser avaliada como melhoria na preparação para chunking (Fases 4–5).
- **Tabelas complexas e layouts em múltiplas colunas:** a extração em texto simples (`page.get_text("text")`) pode perder o alinhamento visual de tabelas densas; o modo estruturado/Markdown do PyMuPDF poderá ser avaliado nas fases de RAG.
- **PDFs protegidos por senha:** são rejeitados explicitamente com `PDFExtractionError` em vez de falhar silenciosamente.
- **Escopo deliberadamente local:** não há banco relacional/vetorial, API HTTP, chunking, embeddings ou LLM nesta fase — todos esses componentes serão incorporados incrementalmente a partir da Fase 2.
