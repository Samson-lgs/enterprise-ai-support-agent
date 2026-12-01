# Framework workflow comparison

The support workflow is intentionally built from ordinary Python tools and
separate specialist instructions so its responsibilities can move between
agent frameworks without changing the RAG implementation.

## Shared workflow

1. Route a support question to a knowledge specialist or an explicitly requested
   escalation.
2. The knowledge specialist calls `search_knowledge_base`, answers only from
   retrieved passages, and cites source filenames.
3. The escalation specialist calls `create_support_ticket` only after user
   consent; the current implementation records a local JSONL entry.
4. Redact email addresses and phone numbers and block recognized instruction
   overrides before model and tool execution.

## Mapping by framework

| Responsibility | Google ADK (current) | CrewAI equivalent | AutoGen equivalent |
| --- | --- | --- | --- |
| Router | Root `Agent` with `sub_agents` | Manager `Agent` in a hierarchical `Crew`, or a `Flow` that selects a crew/task | Selector agent/team, for example `SelectorGroupChat`, selecting a specialist by its description |
| Knowledge specialist | `knowledge_agent` with `search_knowledge_base` | Agent with a knowledge-retrieval tool and a task requiring grounded answers/citations | `AssistantAgent` or equivalent participant with the retrieval function tool |
| Escalation specialist | `escalation_agent` with `create_support_ticket` | Specialist Agent/Task with the local ticket tool and explicit-consent requirement | Participant with the ticket function tool; gate execution with an intervention/approval handler |
| PII and injection guardrails | `before_model_callback` and `before_tool_callback` | Task guardrails, flow callbacks, and validation wrappers around tools | Message/tool intervention handlers and input validation in tool wrappers |
| Shared RAG implementation | `rag_core` functions called by Python tools | The same Python functions wrapped as CrewAI tools | The same Python functions registered as AutoGen function tools |

This table describes an architectural mapping, not a claim that the frameworks
share identical APIs or runtime semantics. A migration would preserve the tool
contracts and policies while replacing the router, specialist definitions, and
callback/approval integration. The current repository depends on Google ADK;
CrewAI and AutoGen are not installed or required.

Official references:

- [CrewAI concepts and hierarchical crews](https://docs.crewai.com/en/concepts/crews)
- [CrewAI task guardrails](https://docs.crewai.com/en/concepts/tasks)
- [AutoGen SelectorGroupChat](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/selector-group-chat.html)
- [AutoGen tool approval with intervention handlers](https://microsoft.github.io/autogen/stable/user-guide/core-user-guide/cookbook/tool-use-with-intervention.html)
