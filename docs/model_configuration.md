# LLM configuration

## Single-LLM runtime

The Gradio `Single LLM Agent` option starts with the primary Gemini model. On HTTP 429, 500, 502, 503 or 504, both LLM modes try `gemini-3.6-flash` and then `gemini-3.5-flash-lite` once each. The HTTP timeout applies per attempt. The planner trace shows each attempt and the responding model. It proposes an ordered plan with explicit registered tool names, parameters, dependencies and optional numeric conditions. The application validates the entire plan, then executes it through the existing `HospitalAgent`, registry and deterministic planner. It does not invoke `parse_command` or silently switch to Rule-based mode.

Environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `GEMINI_API_KEY` | Gemini API credential (`GOOGLE_API_KEY` also accepted) | Required for Gemini requests |
| `MEDBOT_SINGLE_LLM_MODEL` | Gemini planner model | `gemini-3.8-flash` |
| `MEDBOT_LLM_TIMEOUT` | Gemini HTTP timeout in seconds per model attempt | `10` |
| `MEDBOT_LLM_MODEL` | Hybrid semantic parser model | `gemini-3.8-flash` |

Install `requirements.txt` and set `GEMINI_API_KEY` in the local `.env` beside `gradio_app.py`. An existing API key in the server environment takes precedence. Run `python gradio_app.py` for the dashboard. Single LLM Agent calls Gemini for planning. Hybrid calls Gemini for low-confidence parses. Both modes use the same credentials and request timeout. The SQLite action history starts empty on each app launch. The saved inventory snapshot remains in place.

## Structured plan contract

The Pydantic contract in `src/single_llm_agent.py` is:

```json
{
  "clarification_required": false,
  "clarification_message": null,
  "steps": [
    {
      "tool": "inventory.check_stock",
      "params": {"object_id": "siringa_5ml"},
      "depends_on": [],
      "input_bindings": {},
      "condition": null,
      "report_minimum_stock": null
    }
  ]
}
```

Tool names must exactly match the registry. Parameters are checked against each selected tool's registered schema; object IDs must exist in the current world. Dependencies and conditions must refer to prior steps. `auth_provided` is excluded from model-visible schemas and rejected if returned; only the application's explicit simulated authorization control can provide it. Any invalid step rejects the whole plan before execution. A model response cannot invoke a function, access the database or mutate the world.

Gemini receives the plan schema in its system instruction and uses JSON output mode at temperature zero. MedBot validates the returned JSON locally and captures token counts when available.
