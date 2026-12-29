# MedBot software architecture

## Implemented request path

```mermaid
flowchart LR
    UI[Gradio UI<br/>Greek command + selected mode] --> MODE{Architecture}
    MODE --> NLU[UnifiedResolver<br/>Rule-based / Hybrid]
    NLU --> RULE[Symbolic parser<br/>and command planner]
    NLU -. optional fallback .-> HLLM[Gemini<br/>Hybrid parse]
    RULE --> PLAN[Grounded action requests]
    HLLM --> PLAN
    MODE --> SINGLE[SingleLLMAgent<br/>one structured plan call]
    SINGLE --> PLAN2[Explicit tool names<br/>and ordered arguments]
    PLAN2 --> VALIDATE[Full plan and request validation<br/>raw proposal retained]
    VALIDATE --> PREFLIGHT[Dry-run on isolated<br/>world/context copies]
    PREFLIGHT --> AG
    PLAN --> AG[HospitalAgent<br/>dependencies and conditions]
    AG --> REG[Tool Registry<br/>selection and argument validation]
    REG --> SAFE[Deterministic planner<br/>RBAC and safety rules]
    SAFE --> WORLD[HospitalWorld state]
    WORLD --> SQL[(SQLite transaction<br/>inventory snapshot + event)]
    AG --> RESP[Greek result and execution trace]
    SQL --> RESP
    RESP --> UI
```

Rule-based and Hybrid follow `gradio_app.process_command` → `UnifiedResolver.resolve_command` → `command_planner.plan_command` → `HospitalAgent.execute_resolved`. Single-LLM follows `gradio_app.process_command` → `SingleLLMAgent.propose` → Pydantic schema and request-aware plan validation → an isolated dry-run → `HospitalAgent.execute_steps` on the live world. In Single-LLM mode the model emits tool names explicitly; the symbolic parser is not called. Both paths converge on the same `ToolRegistry.execute` and deterministic planner. Raw LLM JSON and the validated plan are separately visible. The preflight catches predictable tool failures before live state changes; it does not span storage commits across all steps. Each individual mutation snapshot is rolled back in memory if its SQLite commit fails.

## Subsystems and boundaries

- **NLU and grounding:** `src/parser.py` recognizes the baseline forms; `src/command_planner.py` groups action clauses, grounds catalog items, resolves context references, asks for missing/ambiguous parameters, and builds sequential or conditional steps. The parser is deterministic. It is not a general-purpose Greek semantic parser.
- **Optional LLM:** `src/llm_parser.py` sends redacted text to Gemini and validates the response with a Pydantic schema. `src/hybrid_parser.py` uses this only as a fallback when symbolic parsing is weak. The LLM has no world, database or tool-execution handle. Its confidence field is not calibrated; the current threshold is a routing heuristic.
- **Single-LLM planning:** `src/single_llm_agent.py` gives one Gemini call the catalog summary and registered tool schemas, then validates model-proposed tool names, entity mentions, explicit counts, requested zones, parameters, result-field dependencies and conditions. It fails closed on missing client/model, timeout, malformed schema or invalid plan. It never falls back to Rule-based NLU and does not rewrite an incompatible tool choice into a different semantic prediction. The raw plan remains visible. Missing quantity clarification can resume a single unambiguous pending mutation without another LLM call. The tool context excludes the trusted `auth_provided` parameter; authorization comes only from the UI's simulated control and remains subject to planner checks.
- **Decision and orchestration:** `src/agent.py` converts intents to registered tool specs, tracks dependencies, binds typed intermediate results and evaluates numeric conditions. Single-LLM preflight runs the same deterministic executor against deep copies and suppresses persistence/audit writes. A failed or clarification-required step prevents dependent actions from running.
- **Tool execution and safety:** `src/tools/registry.py` validates tools, IDs, quantities and argument types. The preexisting planner in `src/planner.py` applies deterministic role, inventory and synthetic interaction rules before changes.
- **State:** `src/world.py` contains the hospital microworld. `src/persistence.py` stores inventory, object open/closed state, user-held stock and execution events in SQLite. Each successful mutation persists world state and event together; a transaction covering an entire multi-step plan is not yet implemented. Dialogue context, role selection and undo history remain in memory.
- **Presentation:** `gradio_app.py` exposes simulated role/location controls, NLU mode, Greek messages, plan/tool/validation traces and inventory. It is a local thesis demonstration UI, not an identity system.

## Technologies in the live path

Python, Gradio, pandas, RapidFuzz, Pydantic, SQLite, pytest and (for optional LLM mode) the Google Gen AI Python SDK. scikit-learn is used for the existing intent-classifier training path. Transformer, CRF and sentence-embedding files in the repository are legacy/experimental and are not loaded by the live resolver.

## Error and trust handling

Hybrid structured-output or connection failure returns to the deterministic interpretation. Single-LLM failures return an error and do not execute or invoke symbolic fallback. Unknown or ambiguous objects and missing quantities stop for clarification. Registry/planner failures do not grant an LLM direct access. If SQLite rejects a successful state mutation, the agent restores the in-memory world and context snapshot. Local audit records are an additional log; SQLite execution rows are the primary transaction-coupled history.

Sequential-LLM (two-stage specialization) is deliberately not implemented in this milestone; it must be added only after the Single-LLM route can be tested with a live Gemini model.

The world and drug interaction checks are synthetic. Do not enter real patient data or describe MedBot as certified clinical decision support.
