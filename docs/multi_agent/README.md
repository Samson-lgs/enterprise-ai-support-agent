# Feature 1: Multi-Agent IT Support

Imagine a school help desk. Instead of one person doing everything, a coordinator sends each problem to a specialist. Our AI works in a similar way.

| Agent | Job |
| --- | --- |
| Support (orchestrator) | Chooses the appropriate specialist |
| Knowledge | Finds answers in company documents |
| Diagnostic | Asks questions and investigates symptoms |
| Resolution | Explains documented troubleshooting steps |
| Escalation | Logs a ticket when the user explicitly requests human help |

## Example

A user says their VPN is not connecting. The diagnostic agent asks about the error and searches the knowledge base. The resolution agent can explain relevant documented steps. If the issue remains unresolved, the user can request escalation. The ticket is logged locally; Slack notification is optional.

```mermaid
flowchart TD
    U[User] --> O[Support router]
    O --> K[Knowledge]
    O --> D[Diagnostic]
    O --> R[Resolution]
    O --> E[Escalation]
    K --> S[Knowledge search]
    D --> S
    R --> S
    E --> T[Local ticket log]
```

## Try it locally

Use Python 3.11 or newer in a virtual environment. From the repository root:

```sh
pip install -e ".[dev,adk]"
adk web agents/
```

Configure your model credentials locally as described in the root README. Never commit API keys.

## Tests

```sh
python -m pytest -q tests/test_agentic_specialists.py
```

These structural tests check agent registration, callback presence and tool isolation. They do not prove that the model always routes correctly. For a manual test, ask about VPN symptoms, inspect the ADK trace, and check that citations are grounded. Then explicitly request escalation and verify the local ticket record.

## Current limitations

The new specialists offer read-only guidance, not autonomous device repair. Routing is model-driven, not a guaranteed deterministic workflow. Existing escalation consent is instruction-based; stronger authorization and approval enforcement belong to a later feature. Live model routing, service integration and full regression tests must be verified before merging.
