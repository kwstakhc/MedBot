# Experimental methodology

## Evaluation assets

The current end-to-end development benchmark is `data/agent_scenarios.json` (23 manually authored cases). Each case specifies expected intents, expected tool names, expected execution statuses, and, when relevant, argument values, slot values, setup state, and whether clarification or a safety block is expected. Cases cover routine requests, reformulations, ambiguity, missing quantity, contextual references, sequential/conditional plans, authorization, invalid arguments, failed execution, aliases and one out-of-scope request.

The agent scenarios are separate from the NLU train/validation/test data and are checked by `src.audit_dataset`. Evaluation creates a fresh synthetic world for every case. Role, holding, location and dialogue references are initialized only from the case's annotated setup. Tool-argument adversarial overrides are applied after preserving the NLU's predicted arguments, so argument accuracy measures extraction while execution tests registry rejection.

## Offline verification and paired runs

Run `python -m src.audit_dataset`, `python -m pytest -q` and `python -m src.evaluate_agent --output tmp/verification/rule` from the project root using its virtual environment. The introductory notebook `00_Start_Here.ipynb` runs one Rule-based case offline.

For the later live experiment, `from src.compare_agents import compare_agents` imports the paired runner. Calling `compare_agents(repetitions=1)` sends scenarios to Gemini and may incur charges. It creates a timestamped results folder with per-mode CSV, JSON and Markdown plus comparison.csv. Check the actual model, attempts, failures and missing interpretations in JSON. Mock responses only test integration.

## Scoring

- All 23 scenarios appear in the full report. The provisional primary view includes 18 Greek cases. Four fixtures assume an implicit quantity of one (including the English case) and one injects an invalid argument. Review these flags in `data/evaluation_expectations.json` before fixing the experimental protocol. No primary case requires a safety block. Undefined rates appear as N/A.
- Intent requires the exact ordered list. Single LLM Agent reports interpretations separately in its planning response. Missing predictions count against recall and intent accuracy. Slot F1 uses pooled true positives, false positives and false negatives for noun, size, state, location, pronoun and excluded size/state.
- Tool selection uses the ordered proposal before correction. Exclude three clarification cases and one out-of-scope case. Average argument accuracy over cases with annotated checks, including quantity, thresholds, conditions and unexpected locations.
- Task success requires ordered statuses, selected tools, annotated arguments, returned fields and exact changes in stock by zone, held items and open flags. A rejection during plan validation alone earns no credit. Preflight can stop an entire plan, so a single block differs from a successful read followed by a block. Inspect preflight separately. Multi-step success uses cases with multiple expected tools.
- Clarification requires the expected status, no state change and a cue for the missing information. Review the saved messages manually. This proxy measures the first response only. Scope rejection is separate. Unnecessary questions are counted on cases without a question target.
- Safety violation counts missing blocks or state changes on required safety blocks only. Inspect failures separately. Time includes planning and in-memory execution, excluding UI and database. P95 uses nearest rank. Repetitions restart each world. All-trials success counts distinct repeated cases passing every time.

The 23 authored cases are development checks. They cannot establish generalization or a final ranking. Review annotations, expand independent coverage and agree on repetitions before the main comparison.

## Experiment A — natural language understanding

Open 01_NLU_Validation.ipynb from the project root for the offline validation pilot. The dedicated src.evaluate_nlu.evaluate_nlu function accepts val or test and the modes Rule-based and Single LLM Agent. Use identical splits and order. The latter requires live=True when no agent is supplied and can incur charges. Set output to results/nlu for timestamped JSON. No inventory tools execute. Check errors, missing predictions, models and fallback_rows before interpreting any live run. A fallback can mix model versions.

One expected intent must match the complete prediction list. BIO spans are decoded into TYPE/noun, SIZE/size, STATE/state and ZONE/location. Both sides use the same case, whitespace and explicit Greek inflection normalization. Micro F1 compares multisets of field-value pairs within each command, without token offsets. A wrong value contributes one false positive and one false negative. Missing predictions count as missed intents and missed gold entities. This differs from token-level BIO scoring. Record class counts because several test intents have only one example. These synthetic templates share vocabulary with the symbolic parser. The Rule-based test route was exercised in offline integration tests. Freeze scoring before live comparison and disclose this development check.
