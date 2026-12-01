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
