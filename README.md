# MedBot — Greek hospital inventory agent

## Πώς να τρέξετε το MedBot στα Windows

Το MedBot είναι μια προσομοίωση νοσοκομειακού αποθέματος που δέχεται εντολές στα ελληνικά. Για την πρώτη εγκατάσταση χρειάζεστε Python 3.10 ή νεότερη και σύνδεση στο διαδίκτυο.

1. Κάντε δεξί κλικ στο ZIP και επιλέξτε **Εξαγωγή όλων**. Ανοίξτε τον φάκελο που περιέχει τα `gradio_app.py` και `requirements.txt`. Στη γραμμή διευθύνσεων της Εξερεύνησης αρχείων γράψτε `powershell` και πατήστε Enter.
2. Για την αρχική εγκατάσταση εκτελέστε τις δύο εντολές με τη σειρά. Περιμένετε να ολοκληρωθεί η καθεμία.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Για να ξεκινήσετε την εφαρμογή, εκτελέστε την παρακάτω εντολή. Σε κάθε επόμενη χρήση αρκεί να την εκτελέσετε από τον ίδιο φάκελο.

   ```powershell
   .\.venv\Scripts\python.exe gradio_app.py
   ```

4. Αφήστε το PowerShell ανοιχτό και ανοίξτε στον browser την τοπική διεύθυνση που εμφανίζει, συνήθως `http://127.0.0.1:7860`.
5. **Για δοκιμή χωρίς κλειδί Gemini**, στο πεδίο **NLU approach (LLM modes use Gemini cloud)** επιλέξτε **Rule-based**. Στην καρτέλα **Συνομιλία** γράψτε «Έλεγξε αν υπάρχουν 10 σύριγγες 5ml» και πατήστε **Αποστολή**. Στην καρτέλα **Απόθεμα** μπορείτε να δείτε τις ποσότητες.

Για να κλείσετε την εφαρμογή, πατήστε **Ctrl+C** στο PowerShell.

**Προαιρετική δοκιμή με Gemini.** Για να χρησιμοποιήσετε την προεπιλεγμένη λειτουργία **Single LLM Agent**, δημιουργήστε δίπλα στο `gradio_app.py` ένα αρχείο με όνομα ακριβώς `.env`. Γράψτε μέσα `GEMINI_API_KEY=το_δικό_σας_κλειδί`, αντικαταστήστε το κείμενο μετά το `=` με το κλειδί σας, αποθηκεύστε και επανεκκινήστε την εφαρμογή. Αυτή η λειτουργία χρειάζεται σύνδεση στο διαδίκτυο.

MedBot extends the existing Greek hospital microworld into a tool-using assistant. Greek commands are grounded in the inventory, converted to ordered action requests, checked by a deterministic planner and tool registry, and executed against the microworld. Successful mutations are persisted to SQLite. The interface and user-facing responses are Greek.

This is a synthetic academic simulator, not a clinical system. Roles and authorization in the Gradio page are demonstration controls, and the interaction checks are synthetic examples.

## Current implementation

- Rule-based Greek/English intent and slot parsing, entity grounding, clarification, context references and conditional multi-step plans.
- Optional Gemini semantic fallback. The language model returns schema-validated JSON; it cannot access or mutate the world or database.
- **Single LLM Agent** option: one Gemini 3.8 Flash cloud request returns explicit registered tool names and a structured multi-step plan, which is validated before the shared deterministic executor runs.
- A tool registry validates tool names, object identifiers, explicit mutation quantities, result fields and argument types before deterministic planner execution.
- The Single-LLM trace preserves the raw model proposal alongside the validated plan; a dry-run preflight checks predictable tool failures on an isolated world copy before live execution.
- SQLite persistence for inventory snapshots and tool execution events, including a single transaction for each successful mutation.
- Gradio dashboard for the simulated role, NLU mode, plan/tool trace, planner outcomes and inventory.
- A cleaned 304-record intent/BIO dataset and 23 independently annotated agent scenarios. The data audit checks utterance and template-family leakage.

The existing ML, CRF and embedding modules remain experimental/legacy code. The live `UnifiedResolver` currently uses the deterministic planner, with an opt-in Gemini fallback; a full classical ML/embedding-to-agent baseline and a four-configuration thesis comparison are not complete.

## Install

Use Python 3.10 or newer from the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dashboard starts in **Single LLM Agent** mode using Google's Gemini Developer API and `gemini-3.8-flash`. Open or create `.env` beside `gradio_app.py`. Paste your key immediately after the equals sign and save the file.

```dotenv
GEMINI_API_KEY=
```

Gemini receives the redacted command, inventory catalog, zone names, tool definitions and limited dialogue context. MedBot validates the response and executes approved tools locally. Rule-based mode works offline. Hybrid uses the same Gemini API key for low-confidence semantic parses. The legacy CRF/embedding/transformer experiments need `requirements-legacy-models.txt` and may download model data.

## Run

```powershell
python -m pytest -q
python -m src.audit_dataset
python -m src.evaluate_agent --output benchmark_agent
python gradio_app.py
```

To recreate the dataset and train the legacy NLU baselines before evaluating them:

```powershell
python -m src.generate_dataset
python -m src.audit_dataset
python -m src.train_intent_classifier
python -m src.train_slot_tagger
```

Open `http://127.0.0.1:7860` for the dashboard. Set `MEDBOT_DB_PATH` to use a different SQLite file. `python -m src.evaluate_agent --nlu-mode "Hybrid (Gemini cloud)" --output benchmark_hybrid` runs the optional mode; results are only meaningful when Gemini/model availability is recorded and confirmed.

The Single-LLM planner has mock-based regression tests. Its guards reject unrequested mutations, unsupported entities, quantities or locations, and incompatible tool choices without silently rewriting the model's semantic prediction. The full pytest suite passes (**97 tests**); consult `docs/model_configuration.md`, `docs/single_llm_stabilization.md` and `docs/testing.md` for the configuration, corrections and test limits. Benchmarking remains separate from these development checks.

`benchmark_agent.csv` and `benchmark_agent.md` are generated measured outputs, not prefilled claims. The checked-in `benchmark_smoke.*` files are old NLU-only smoke results and do not represent current end-to-end results. The scenario set is small and development-oriented; use the methodology and compliance documents before citing metrics in a thesis.

## Project map

- `src/command_planner.py`, `src/unified_resolver.py`: read-only NLU grounding and plan construction.
- `src/agent.py`, `src/tools/registry.py`: ordered orchestration, tool selection, validation, execution and traces.
- `src/single_llm_agent.py`: independent one-call LLM planning path; see `docs/model_configuration.md`.
- `src/planner.py`, `src/world.py`: deterministic rules and hospital microworld.
- `src/persistence.py`: local SQLite persistence.
- `gradio_app.py`: demonstration UI.
- `src/evaluate_agent.py`, `data/agent_scenarios.json`: end-to-end evaluator and annotated scenarios.
- `THESIS_COMPLIANCE.md`, `docs/`: requirement traceability, architecture, data, evaluation and tests.
