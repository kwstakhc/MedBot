"""Audit BIO annotations and leakage boundaries for MedBot datasets."""
import json
from pathlib import Path

from src.generate_dataset import normalize_utterance, template_group


ROOT = Path(__file__).resolve().parents[1]


def audit():
    split_rows = {
        name: json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("train", "val", "test")
    }
    scenario_rows = json.loads((ROOT / "data" / "agent_scenarios.json").read_text(encoding="utf-8"))
    errors = []
    normalized = {}
    grouped = {}
    utterance_leakage = 0
    template_leakage = 0
    for split, rows in split_rows.items():
        normalized[split] = set()
        grouped[split] = set()
        for row_index, row in enumerate(rows):
            if len(row.get("tokens", [])) != len(row.get("tags", [])):
                errors.append(f"{split}[{row_index}] token/tag length mismatch")
            if not row.get("intent"):
                errors.append(f"{split}[{row_index}] missing intent")
            text = normalize_utterance(row)
            key = template_group(row)
            if text in normalized[split]:
                errors.append(f"duplicate utterance inside {split}: {text}")
            normalized[split].add(text)
            grouped[split].add(key)

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = normalized[left] & normalized[right]
        template_overlap = grouped[left] & grouped[right]
        utterance_leakage += len(overlap)
        template_leakage += len(template_overlap)
        if overlap:
            errors.append(f"utterance leakage {left}/{right}: {len(overlap)}")
        if template_overlap:
            errors.append(f"template-family leakage {left}/{right}: {len(template_overlap)}")

    eval_keys = [
        (" ".join(item["text"].split()).casefold(), json.dumps(item.get("setup", {}), sort_keys=True))
        for item in scenario_rows
    ]
    if len(eval_keys) != len(set(eval_keys)):
        errors.append("duplicate agent scenario (same text and setup)")
    eval_texts = [key[0] for key in eval_keys]
    for text in eval_texts:
        if any(text in values for values in normalized.values()):
            errors.append(f"agent scenario overlaps NLU split: {text}")

    report = {
        "split_counts": {name: len(rows) for name, rows in split_rows.items()},
        "total_nlu_records": sum(map(len, split_rows.values())),
        "agent_scenarios": len(scenario_rows),
        "template_family_leakage": template_leakage,
        "utterance_leakage": utterance_leakage,
        "annotation_alignment_errors": sum(
            len(row.get("tokens", [])) != len(row.get("tags", []))
            for rows in split_rows.values() for row in rows
        ),
        "errors": errors,
        "passed": not errors,
    }
    return report


if __name__ == "__main__":
    result = audit()
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
