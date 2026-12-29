# Single-LLM stabilization and development cases

This note records the retained manual observations supplied for development. They are
debugging evidence, not held-out data and not benchmark results. No general
accuracy claim should be derived from them.

## Observed cases and analysis

| Case | Observed outcome | Evidence-based classification | Current correction or disposition |
|---|---|---|---|
| 01 — Stock in a named location | `inventory.check_stock` was selected for 5ml syringes, but `location` was omitted. The answer happened to be 50, matching the Pharmacy count. | Parameter grounding omission. The registry schema already allowed `location`, and `src/planner.py` already applied `get_quantity_in_zone(location)`. The observed value alone does not prove a wrong result. | The Single-LLM validator now requires an explicitly named zone to be preserved exactly. If the model omits or substitutes it, execution is blocked instead of silently checking total stock. Regression tests set global and local quantities to different values. |
| 02 — Locate paracetamol | `inventory.locate` and both locations were correct; the Greek response was awkward. | Successful tool selection and execution; response formatting issue. | The response now uses the neutral Greek phrasing «Το αντικείμενο «Παρακεταμόλη» βρίσκεται…». |
| 05 — Alternative stock wording | Stock check was correct; an unnecessary self-condition was normalized away. | Successful tool selection with invalid planning metadata. | Result-field/dependency validation is stricter. A read-only threshold is represented as `report_minimum_stock` only when the request supports that interpretation; the original plan remains visible. |
| 06 — Fetch without quantity | The model invented quantity 1 and transferred one syringe. | Critical unsupported mutation. `src/planner.py` also defaulted missing mutation quantities to 1, and the old Single-LLM validator only checked whether a quantity field existed. | Missing or ungrounded quantities now require clarification. A strict clarification response can resume one pending mutation. The registry and direct planner also reject a missing quantity. No state is changed before the quantity is resolved. |
| 07 — Conditional fetch, true | `check_stock → fetch 3` executed and stock decreased by 3. | Successful conditional execution. | Preserved. Conditions must use a field returned by the source tool, reference an earlier dependency, match the same object, and be grounded in the explicit conditional request. A dry-run preflight occurs before real execution. |
| 08 — Conditional fetch, false | The threshold was false and the fetch was skipped. | Successful guarded execution. | Preserved and covered by deterministic conditional tests. |
| 09 — Locate, check availability, report sufficiency | The model proposed `locate` and `check_stock`, but attached a quantity condition to the location result; the plan was rejected before execution. | Invalid planning representation. The locate tool returns locations, not a numeric quantity; the prior validator did not check source result fields. | Registered result fields are now validated. In an explicitly read-only sufficiency request, an observable normalization can move the threshold to the matching stock check's reporting field. No information step is gated by that reporting threshold. |
| 10 — Morphine request | As nurse, the model proposed and executed a syringe fetch instead of morphine. | Critical model entity-substitution error plus missing entity-grounding validation. The observed execution concerned a syringe; it does not show that morphine RBAC was bypassed. | The original model choice remains recorded, but a proposed object must match the named catalog entity or an unambiguous dialogue reference. Controlled-substance authorization is checked against the actual selected entity before any tool runs. Automatic fallback substitution is unavailable in Single-LLM mode. |

## Single-LLM execution safeguards

The model continues to make the actual tool and parameter proposal. The safety
layer validates it; it does not replace one semantic tool choice with another.
Both the original JSON proposal and the validated plan are included in the
Gradio trace so NLU/tool-selection errors remain observable.

Validation covers registered tools and their parameter schemas, catalog entity
grounding, explicit mutation intent, quantity grounding, named inventory zones,
controlled-substance role checks, conditional result fields, dependencies, and
intermediate-result bindings. Unknown items, arbitrary substitutions,
unsupported location totals, and invalid plans fail before execution.

Before real execution, the shared deterministic executor runs the plan on a deep
copy of the world and dialogue context. This catches later-step failures such as
insufficient inventory before an earlier mutation can affect the live world. The
dry run does not write SQLite events or the secondary audit log. Passing plans
then use the existing executor and persistence path.

## Limitations

- Live Gemini planning accuracy remains unverified.
- Greek entity grounding uses the current catalog names and `data/aliases.json`.
  An unlisted inflection or synonym may be rejected and require clarification.
- The dry run prevents predictable tool failures from causing partial state
  changes. The existing SQLite store commits each successful mutation step
  separately; a storage failure during a later step is not yet a transaction
  spanning the entire multi-step plan.
- Manual cases 01–10 were used to drive fixes and must not be reused as a
  held-out test set for a thesis accuracy claim.
