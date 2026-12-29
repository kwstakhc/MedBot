"""Paired development runs. Calling compare_agents uses Gemini unless a client is injected."""
import csv
from pathlib import Path
from datetime import datetime, timezone
from src.evaluate_agent import SINGLE, evaluate, load_scenarios


def compare_agents(scenarios=None, repetitions=1, output=None, *, llm=None):
    if scenarios is None:
        scenarios = load_scenarios()
    elif isinstance(scenarios, (str, Path)):
        scenarios = load_scenarios(scenarios)
    cases = list(scenarios)
    folder = Path(output or "results") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder.mkdir(parents=True, exist_ok=False)
    reports = {}
    for mode, name in [("Rule-based", "rule"), (SINGLE, "single")]:
        reports[mode] = evaluate(folder / name, cases, mode, repetitions=repetitions,
                                 llm=llm if mode == SINGLE else None)
    comparison = []
    for group in ("primary", "summary"):
        for key, value in reports["Rule-based"][group].items():
            if isinstance(value, (float, int)) and not isinstance(value, bool) or value is None:
                comparison.append(dict(group=group, metric=key,
                                       **{mode: report[group][key] for mode, report in reports.items()}))
    with (folder / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=comparison[0].keys())
        writer.writeheader()
        writer.writerows(comparison)
    return {"folder": str(folder), "comparison": comparison, "reports": reports}

