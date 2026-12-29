# MedBot Dataset Description

The supplied archive contained 600 annotated records (420 train, 90 validation,
90 test). Those records reduced to 275 distinct utterances and leaked exact
commands across every split. The generator now removes exact duplicates before
creating usable, intent-stratified model splits. Five additional close-command
formulations yield 280 baseline records. The extension adds 24 unique stock and location requests.

- **Current usable records**: 304 unique commands across eight intents.
- **Generation method**: combinatorial Greek hospital templates and authored
  short/elliptical requests.
- **Labels**: `intent` and token-aligned BIO tags (`TYPE`, `SIZE`, `STATE`, `ZONE`).
- **Splits**: grouped by intent and slot-normalized template to prevent both
  exact-command and template-family leakage. Family sizes make the final split
  counts approximate rather than exactly 70/15/15; use the audit output as the
  source of exact counts.
- **Seed**: 42.
- **Leakage rule**: identical utterances are deduplicated and template families
  are assigned as a whole to one split.
  The original 600 rows are archived in
  `data/legacy_original/` for audit only, not for model training or evaluation.

Complex, ambiguous, context-dependent and conditional tool-use scenarios are
annotated separately in `data/agent_scenarios.json` because their gold labels
include ordered plans and execution outcomes.
