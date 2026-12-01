# Enterprise AI Support Agent

An installable Python library for building an enterprise AI support agent with Retrieval-Augmented Generation (RAG).

## Setup

Create and activate the virtual environment, then install the package in editable mode:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

## Development Workflow

- Active development happens on the `dev` branch.
- Verify the editable package import:

```powershell
python -c "import enterprise_ai_support_agent; print(enterprise_ai_support_agent.__version__)"
```

## Day 2: Document Loading, Tokenization, and Chunking

Load the sample enterprise documents (`data/sample_docs/`) with LangChain's `PyPDFLoader` and `TextLoader`, inspect `tiktoken` (`cl100k_base`) tokenization, and split into 500-token chunks with 50-token overlap using `RecursiveCharacterTextSplitter.from_tiktoken_encoder`:

```powershell
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.cli
```

## Day 3: Local Embeddings & ChromaDB Indexing

Embed document chunks locally using `sentence-transformers/all-MiniLM-L6-v2` (\$0 API cost) and persist them in ChromaDB (`data/chroma_db/`) with `source_filename`, `section`, and `chunk_id` metadata for filtered retrieval:

```powershell
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.index_cli --reset
.\.venv\Scripts\python.exe -m enterprise_ai_support_agent.rag.index_cli --skip-index --filter-file it_support_handbook.pdf --query "How do I reset Okta MFA?"
```

Run tests and linter:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check src tests
```
