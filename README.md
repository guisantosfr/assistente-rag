# Assistente RAG

Assistente inteligente capaz de responder perguntas com base em documentos fornecidos pelo usuário.

## Objetivo

Projeto desenvolvido como parte da jornada de qualificação em Engenharia de Inteligência Artificial.

## Tecnologias

- Python
- Pandas
- NumPy
- PostgreSQL
- FastAPI
- pgvector

## Ambiente de desenvolvimento

### Criar ambiente virtual

python3 -m venv .venv

### Ativar ambiente

source .venv/bin/activate

### Instalar dependências

pip install -e ".[dev]"

### Executar aplicação

python -m assistente_rag.main

### Executar testes

pytest