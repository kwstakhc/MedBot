# Tests and verification

## Test commands

From the project root:

```powershell
python -m pytest -q
python -m src.audit_dataset
python -m src.evaluate_agent --output benchmark_agent
```

The full pytest suite includes prior world/planner/parser tests plus tool registration and validation, Greek multi-step integration, conditional skip behavior, missing/ambiguous arguments, context resolution, SQLite persistence/rollback, structured LLM schema parsing with a fake client, LLM failure fallback, entity and explicit-quantity grounding, location preservation, raw-versus-validated plan visibility, result-field/dependency validation, two-turn clarification, isolated preflight behavior, and Gradio callbacks for Rule-based and Single-LLM paths. Latest run after this stabilization pass: **97 passed in 11.73s** using the workspace Windows Python 3.12 virtual environment.

The Gradio integration test imports the app without constructing the Blocks tree, calls `process_command`, exercises a fetch and undo, and uses a temporary SQLite path. A mocked Single-LLM callback checks architecture selection and its distinct backend. Gemini calls are mocked for deterministic unit tests; no live Gemini calls were made during this stabilization pass. The scenario evaluator creates fresh worlds and does not require Gemini in Rule-based mode.

## Results

Record the actual output of the commands above in the delivery notes. Dataset audit is a separate check and is not counted as a pytest test. The evaluator is also not a test suite; it produces measured metrics from its annotated development scenarios.

## Test coverage gaps

- Gradio HTTP/browser behavior and concurrent user sessions are not exercised; the callback is tested by direct invocation. Constructing `gr.Blocks()` was not completed in this Windows 11/Python 3.14.2 environment: Gradio 6.31 stalled while `safe_get_lock()` created an asyncio event loop/self-pipe. Use a supported Python/Gradio environment and verify the browser demo before presentation.
- Persistence rollback is covered for a simulated failed commit, but SQLite crash/power-loss and concurrent writers are not stress-tested.
- SQLite rollback is tested for failure of an individual mutation commit. A database transaction spanning every step in a multi-step plan is not implemented; a later storage failure can occur after an earlier successful step was committed.
- The Single-LLM dry run catches predictable tool failures before live execution, but it is not a concurrency lock or a substitute for a multi-step database transaction.
- The benchmark has a small number of synthetic safety cases and does not substantiate a general zero-violation claim.
- CRF, transformer and embedding experiments are not part of the live application test run; downloads and model artifacts are not required by the active resolver.
