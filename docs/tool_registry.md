# Tool registry and execution contract

## Registered tools

`src/tools/registry.py` maps supported symbolic intents to one unique registered tool. Each `ToolSpec` exposes a machine-readable schema, description, intent, mutation flag, required parameters, and result fields used by condition and binding validation. Current names include `inventory.fetch`, `inventory.give`, `inventory.check_stock`, `inventory.locate`, `inventory.inspect`, `inventory.place`, `inventory.open` and `inventory.close`.

`HospitalAgent.execute_resolved` selects tools through `ToolRegistry.select`; the resolver does not hardcode execution branches. `ToolRegistry.execute` rejects unknown tools, extra argument names, unknown IDs, invalid object lists, non-positive/non-integer quantities, wrong boolean/string types and invalid medication lists before delegating to the existing deterministic planner. Fetch, give and place require an explicit positive integer quantity; stock checks require an object ID or object-ID list and accept an optional zone filter.

## Execution controls

- NLU output is an action request, never a state mutation.
- A plan is converted into `ToolStep` objects with optional dependencies, intermediate-result bindings, numeric conditions and reporting thresholds.
- Single-LLM retains both raw model JSON and its validated plan. The model still chooses tools; entity, quantity, location, role, dependency and result-field checks reject unsupported proposals rather than silently changing them.
- Single-LLM runs a deterministic preflight on deep copies of the world and context before executing a plan against live state. This catches predictable later-step failures before an earlier mutation is committed. Dry-run mode writes neither SQLite records nor the secondary audit log.
- Any clarification in a planned command pauses the whole plan before tools execute. Failed steps cause dependent steps to be skipped.
- The planner applies role and inventory rules independently of the language model.
- A successful state-changing tool call is persisted as one SQLite transaction with its inventory snapshot and execution event. If that commit fails, the agent restores the pre-execution world and context. A transaction spanning every mutation in a multi-step plan is not yet implemented; a storage failure on a later step can follow an already committed earlier step.
- The local text audit log records successful fetches as a secondary side effect; SQLite execution events are the authoritative application history.

## Parameter and safety boundaries

The registry validates structure and catalog identifiers. `src/planner.py` remains the source of domain rule enforcement (availability, object/container state, access restrictions and synthetic interaction constraints). The rules and medications are educational examples; the tool registry is not a clinical prescribing or dispensing control system.

See `tests/test_agent_tools.py`, `tests/test_agent_end_to_end.py` and `tests/test_hybrid_safety.py` for tested cases. Tool names, schemas, safety rules and tests should be updated together when extending the catalog.
