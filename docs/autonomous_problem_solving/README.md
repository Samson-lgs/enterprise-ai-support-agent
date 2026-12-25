# How the assistant investigates an issue

Suppose your VPN stops connecting after sign-in. The diagnostic assistant can look up “VPN sign-in errors” and “VPN verification prompts” in one plan. It searches company documents. It cannot see your laptop or change settings.

```mermaid
flowchart TD
    A[Describe the issue] --> B[Check one to five searches]
    B -->|Invalid| C[Stop before searching]
    B -->|Valid| D[Search in order]
    D -->|Missing results or timeout| E[Stop and keep earlier evidence]
    D -->|All searches returned results| F[Review documents]
    E --> G[Show available sources]
    F --> G
```

A source shows where a passage came from. Check whether it applies to your case. A successful search does not prove the problem is fixed. Never enter passwords or sign-in codes.

## Try it

Follow the [project setup](../../README.md) for the three services and load a VPN guide. Ask “My VPN fails after sign-in. Can you check the troubleshooting guide?” In the agent trace, look for `investigate_issue`. The model chooses when to use it. The chat API lists each unique filename, section and chunk once.

## Check it without a live model

With Python 3.11 in the project environment, run

```sh
python -m pip install -e '.[dev,adk,services]'
python -m pytest -q tests/test_agentic_specialists.py tests/test_services.py
```

The tests use simulated searches and agent responses. Each plan allows up to five searches with a five-second wait per search. The diagnostic tool cannot create a ticket.
