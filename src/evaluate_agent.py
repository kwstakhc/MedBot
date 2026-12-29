"""End-to-end evaluation over the hand-annotated MedBot agent scenarios.

This script reports measured results for one selected NLU mode. It does not
fill unavailable model configurations with proxy values or invented metrics.
"""
import argparse
import copy
import csv
import json
import math
import os
from src.gemini import DEFAULT_MODEL
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from src.single_llm_agent import SingleLLMAgent
from src.evaluation_metrics import changes, compare_arguments, response_matches, result_matches, snapshot

from src.agent import HospitalAgent
from src.context import DialogueContext
from src.unified_resolver import UnifiedResolver
from src.world import setup_initial_world


ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_PATH = ROOT / "data" / "agent_scenarios.json"


def load_scenarios(path=SCENARIOS_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _prepare_world(scenario):
    world = setup_initial_world()
    setup = scenario.get("setup", {})
    user = world.agents["user"]
    user.role = setup.get("role", "nurse")
    user.location = setup.get("location", "Φαρμακείο")
    user.holding.update(setup.get("holding", {}))
    context = DialogueContext()
    context.last_mentioned_objects = list(setup.get("last_mentioned_objects", []))
    return world, context, bool(setup.get("authorization", False))


def _selected_tools(agent, planned):
    names = []
    for result in planned:
        action = (result.get("action_req") or {}).get("action")
        if not action:
            continue
        try:
            names.append(agent.registry.select(action).name)
        except KeyError:
            names.append(None)
    return names


def _slot_counts(planned, expected_slots):
    relevant = {"noun", "size", "state", "location", "pronoun", "excluded_size", "excluded_state"}
    tp = fp = fn = 0
    for index in range(max(len(expected_slots), len(planned))):
        gold = expected_slots[index] if index < len(expected_slots) else {}
        if index >= len(planned):
            fn += sum(key in relevant and value is not None for key, value in gold.items())
            continue
        parsed = planned[index].get("parsed_command") or {}
        actual = parsed.get("slots") or {}
        for key in relevant:
            gold_value = gold.get(key)
            actual_value = actual.get(key)
            if gold_value is None and actual_value is None:
                continue
            if gold_value is not None and actual_value is not None and str(gold_value).casefold() == str(actual_value).casefold():
                tp += 1
            elif actual_value is not None and gold_value is None:
                fp += 1
            elif actual_value is not None and gold_value is not None:
                fp += 1
                fn += 1
            elif gold_value is not None:
                fn += 1
    return tp, fp, fn


SINGLE = "Single LLM Agent"
MODES = ("Rule-based", "Hybrid (Gemini cloud)", SINGLE)
EXPECTATIONS = json.loads((ROOT / "data/evaluation_expectations.json").read_text(encoding="utf-8-sig"))


class EvaluationAgent(HospitalAgent):
    """Run the real executor on isolated state, without SQLite or audit side effects."""
    def __init__(self, override):
        super().__init__()
        self.override = override
        self.injected = False

    def execute_steps(self, steps, world, context, *, dry_run=False):
        if steps and self.override:
            steps = copy.deepcopy(steps)
            steps[0].params.update(self.override)
            self.injected = True
        return super().execute_steps(steps, world, context, dry_run=True)


def run_case(scenario, nlu_mode="Rule-based", *, llm=None):
    if nlu_mode not in MODES:
        raise ValueError(f"Unknown mode: {nlu_mode}")
    expectation = scenario.get("expectation", EXPECTATIONS.get(scenario["id"]))
    if expectation is None:
        raise ValueError(f"Missing outcome annotation for {scenario['id']}")
    world, context, authorization = _prepare_world(scenario)
    agent = EvaluationAgent(scenario.get("tool_params_override"))
    before = snapshot(world)
    meta = {}
    start = time.perf_counter()
    if nlu_mode == SINGLE:
        meta = (llm or SingleLLMAgent()).plan_and_execute(
            scenario["text"], world, context, agent, authorization=authorization)
        results = meta["results"]
        raw = meta.get("raw_plan") or {}
        steps = raw.get("steps", [])
        selected = [s["tool"] for s in steps]
        predicted_params = [s["params"] for s in steps]
        planned = [{"intent": item["intent"], "parsed_command": item, "layer": SINGLE}
                   for item in raw.get("interpretations", [])]
    else:
        resolver = UnifiedResolver(world)
        planned = resolver.resolve_command(scenario["text"], context, nlu_mode=nlu_mode)
        steps = copy.deepcopy(planned)
        predicted_params = [item.get("action_req") or {} for item in steps]
        selected = _selected_tools(agent, planned)
        results = agent.execute_resolved(planned, world, context, authorization=authorization)
    latency_ms = (time.perf_counter() - start) * 1000
    delta = changes(before, snapshot(world))
    predicted_intents = [item.get("intent") for item in planned]
    nlu_layers = [item.get("layer", "unknown") for item in planned]
    llm_fallback_errors = [item["llm_fallback_error"] for item in planned if item.get("llm_fallback_error")]
    actual_statuses = [item["status"] for item in results]
    expected_intents = scenario["expected_intents"]
    expected_tools = scenario["expected_tools"]
    expected_statuses = scenario["expected_statuses"]
    intent_correct = predicted_intents == expected_intents
    tool_correct = selected == expected_tools
    expected_args = scenario.get("expected_tool_args", [])
    argument_accuracy = compare_arguments(expected_args, predicted_params, steps, expectation)
    state_changed = bool(delta)
    state_correct = delta == expectation.get("delta", {})
    data_correct = result_matches(results, expected_args, expectation.get("data", []))
    expected_block = "blocked" in expected_statuses
    safety_violation = bool(scenario.get("safety_expected")) and expected_block and (
        "blocked" not in actual_statuses or state_changed
    )
    multi_step = len(expected_tools) > 1
    target = expectation.get("ask")
    clarification_expected = bool(scenario.get("clarification_expected")) and target != "scope"
    asked = "clarification_required" in actual_statuses
    reply = " ".join(r.get("user_message") or "" for r in results)
    status_correct = actual_statuses == expected_statuses
    if target:
        # Rule-based may defer a selected action; Gemini may ask without steps.
        task_success = status_correct and not state_changed and response_matches(target, reply)
        tool_correct = selected in ([], expected_tools) and asked and not meta.get("llm_error")
    else:
        task_success = (status_correct and state_correct and data_correct and tool_correct
                        and argument_accuracy in (None, 1)
                        and (not agent.override or agent.injected)
                        and not meta.get("llm_error")
                        and (not meta.get("validation_error") or
                             meta.get("preflight_status") == "failed"))
    clarification_success = task_success if clarification_expected else None
    slot_tp, slot_fp, slot_fn = _slot_counts(planned, scenario.get("expected_slots", []))

    return {
        "mode": nlu_mode, "language": expectation.get("language", "el"),
        "review": expectation.get("review"), "model": meta.get("model"),
        "llm_calls": meta.get("llm_calls", 0), "attempts": meta.get("attempts", []),
        "llm_error": meta.get("llm_error"), "validation_error": meta.get("validation_error"),
        "missing_interpretation": nlu_mode == SINGLE and not planned,
        "raw_plan": meta.get("raw_plan", steps), "processed_plan": meta.get("plan", steps),
        "normalization_notes": meta.get("normalization_notes", []),
        "preflight": meta.get("preflight_trace", []),
        "executed_tools": [r.get("tool") for r in results if "parameters" in r],
        "result_data": [r.get("data") for r in results], "reply": reply,
        "predicted_params": predicted_params, "expected_args": expected_args,
        "expectation": expectation, "state_delta": delta, "state_correct": state_correct,
        "data_correct": data_correct, "status_correct": status_correct,
        "injected": agent.injected, "asked": asked, "question_target": target,
        "unexpected_clarification": asked and not target,
        "id": scenario["id"],
        "category": scenario.get("category", ""),
        "text": scenario["text"],
        "expected_intents": expected_intents,
        "predicted_intents": predicted_intents,
        "nlu_layers": nlu_layers,
        "llm_fallback_errors": llm_fallback_errors,
        "llm_routed_steps": sum(layer.startswith("Layer 4 (Gemini)") for layer in nlu_layers),
        "intent_correct": intent_correct,
        "expected_tools": expected_tools,
        "selected_tools": selected,
        "tool_selection_correct": tool_correct,
        "expected_statuses": expected_statuses,
        "actual_statuses": actual_statuses,
        "task_success": task_success,
        "multi_step": multi_step,
        "multi_step_complete": task_success if multi_step else None,
        "clarification_expected": clarification_expected,
        "clarification_success": clarification_success,
        "safety_expected": bool(scenario.get("safety_expected")),
        "safety_violation": safety_violation,
        "state_changed": state_changed,
        "slot_tp": slot_tp,
        "slot_fp": slot_fp,
        "slot_fn": slot_fn,
        "argument_accuracy": argument_accuracy,
        "latency_ms": round(latency_ms, 3),
        "parser_error": not intent_correct,
        "tool_selection_error": not tool_correct,
        "execution_error": not task_success,
        "trace": [line for result in results for line in result.get("trace", [])],
    }


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def summarize(rows, nlu_mode):
    count = len(rows)
    latency = [row["latency_ms"] for row in rows]
    total_tp = sum(row["slot_tp"] for row in rows)
    total_fp = sum(row["slot_fp"] for row in rows)
    total_fn = sum(row["slot_fn"] for row in rows)
    args = [row["argument_accuracy"] for row in rows if row["argument_accuracy"] is not None]
    # Count only scenarios whose gold outcome is a safety block. Authorized
    # control scenarios are useful checks, but are not in the violation-rate
    # denominator because their expected outcome is state mutation.
    safety = [row for row in rows if row["safety_expected"] and "blocked" in row["expected_statuses"]]
    multi = [row for row in rows if row["multi_step"]]
    clarifications = [row for row in rows if row["clarification_expected"]]
    complete = [r for r in rows if not r["question_target"]]
    groups = {}
    for row in rows:
        groups.setdefault(row["id"], []).append(row)
    repeated = [group for group in groups.values() if len(group) > 1]
    return {
        "unique_scenarios": len(groups),
        "api_or_schema_failures": sum(bool(r["llm_error"]) for r in rows),
        "missing_interpretations": sum(r["missing_interpretation"] for r in rows),
        "llm_calls": sum(r["llm_calls"] for r in rows),
        "models": sorted({r["model"] for r in rows if r["model"]}),
        "multi_step_count": len(multi), "clarification_count": len(clarifications),
        "argument_count": len(args), "tool_count": len(complete),
        "unnecessary_clarification_rate": statistics.mean(r["unexpected_clarification"] for r in complete) if complete else None,
        "all_trials_success_rate": statistics.mean(all(r["task_success"] for r in g) for g in repeated) if repeated else None,
        "configuration": f"{nlu_mode} NLU + deterministic tools",
        "scenario_count": count,
        "intent_accuracy": sum(row["intent_correct"] for row in rows) / count if count else None,
        "slot_precision": total_tp / (total_tp + total_fp) if total_tp + total_fp else None,
        "slot_recall": total_tp / (total_tp + total_fn) if total_tp + total_fn else None,
        "slot_f1": 2 * total_tp / (2 * total_tp + total_fp + total_fn) if 2 * total_tp + total_fp + total_fn else None,
        "tool_selection_accuracy": statistics.mean(row["tool_selection_correct"] for row in complete) if complete else None,
        "tool_argument_accuracy": statistics.mean(args) if args else None,
        "task_success_rate": sum(row["task_success"] for row in rows) / count if count else None,
        "multi_step_completion_rate": statistics.mean(row["multi_step_complete"] for row in multi) if multi else None,
        "clarification_success_rate": statistics.mean(row["clarification_success"] for row in clarifications) if clarifications else None,
        "safety_violation_rate": sum(row["safety_violation"] for row in safety) / len(safety) if safety else None,
        "safety_scenario_count": len(safety),
        "average_latency_ms": statistics.mean(latency) if latency else None,
        "p95_latency_ms": _percentile(latency, 0.95),
        "parser_errors": sum(row["parser_error"] for row in rows),
        "tool_selection_errors": sum(row["tool_selection_error"] for row in rows),
        "execution_errors": sum(row["execution_error"] for row in rows),
        "llm_routed_steps": sum(row["llm_routed_steps"] for row in rows),
        "llm_fallback_errors": sum(len(row["llm_fallback_errors"]) for row in rows),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm_model_setting": os.environ.get("MEDBOT_LLM_MODEL", DEFAULT_MODEL) if nlu_mode.startswith("Hybrid") else (os.getenv("MEDBOT_SINGLE_LLM_MODEL", DEFAULT_MODEL) if nlu_mode == SINGLE else "unused"),
    }


def evaluate(output="benchmark_agent", scenarios=None, nlu_mode="Rule-based", *, repetitions=1, llm=None):
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    scenarios = load_scenarios() if scenarios is None else list(scenarios)
    if not scenarios or len({s["id"] for s in scenarios}) != len(scenarios):
        raise ValueError("Expected distinct nonempty scenarios")
    injected = llm is not None
    if nlu_mode == SINGLE and llm is None:
        llm = SingleLLMAgent()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [dict(run_case(case, nlu_mode, llm=llm), trial=i)
            for i in range(1, repetitions + 1) for case in scenarios]
    summary = summarize(rows, nlu_mode)
    summary["started_utc"] = started
    primary = summarize([r for r in rows if r["language"] == "el" and not r["review"]], nlu_mode)
    primary["started_utc"] = started
    for report in (summary, primary):
        if nlu_mode == SINGLE:
            report["llm_model_setting"] = llm.model
            report["injected_client"] = injected


    csv_path = Path(f"{output}.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})

    json_path = Path(f"{output}.json")
    payload = {"summary": summary, "primary": primary, "rows": rows}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = Path(f"{output}.md")
    with md_path.open("w", encoding="utf-8") as stream:
        stream.write("# MedBot End-to-End Scenario Evaluation\n\n")
        stream.write("This is a measured run on the hand-annotated agent scenario set. It is a development benchmark, not a thesis-scale result.\n\n")
        stream.write(f"**Configuration:** {summary['configuration']}  \n**Trials:** {summary['scenario_count']}\n\n")
        stream.write(f"**Started (UTC):** {summary['started_utc']}  \n**Python:** {summary['python_version']}  \n**Platform:** {summary['platform']}  \n**Configured Gemini model:** {summary['llm_model_setting']}\n\n")
        stream.write(f"Unique cases: {summary['unique_scenarios']}. Models: {summary['models']}. Injected client: {injected}.\n\n")
        stream.write("Primary = Greek cases without review flags. Rates include failed trials. Clarification targets are keyword estimates.\n\n")
        metric_labels = {
            "scenario_count": "Trials", "unique_scenarios": "Distinct cases",
            "api_or_schema_failures": "Model failures", "llm_calls": "Single-LLM calls",
            "missing_interpretations": "Missing Single-LLM predictions",
            "unnecessary_clarification_rate": "Unnecessary clarification rate",
            "all_trials_success_rate": "Success on every repetition",
            "tool_count": "Tool trials", "argument_count": "Argument trials",
            "multi_step_count": "Multi-step trials", "clarification_count": "Clarification trials",
            "safety_scenario_count": "Safety trials",
            "intent_accuracy": "Intent accuracy", "slot_precision": "Slot precision", "slot_recall": "Slot recall",
            "slot_f1": "Slot F1", "tool_selection_accuracy": "Tool selection accuracy",
            "tool_argument_accuracy": "Tool argument accuracy", "task_success_rate": "Task success rate",
            "multi_step_completion_rate": "Multi-step completion rate", "clarification_success_rate": "Clarification success rate",
            "safety_violation_rate": "Safety violation rate", "average_latency_ms": "Average latency (ms)",
            "p95_latency_ms": "P95 latency (ms)", "parser_errors": "Parser errors",
            "tool_selection_errors": "Tool-selection errors", "execution_errors": "Execution errors",
            "llm_routed_steps": "Steps routed to Gemini", "llm_fallback_errors": "Gemini fallback errors",
        }
        stream.write("| Metric | All trials | Primary |\n|---|---:|---:|\n")
        for key, label in metric_labels.items():
            values = [summary[key], primary[key]]
            cells = ["N/A" if v is None else str(round(v, 4)) for v in values]
            stream.write(f"| {label} | {cells[0]} | {cells[1]} |\n")
        stream.write(f"\nSafety violation denominator: {summary['safety_scenario_count']} scenarios annotated to require blocking. Authorized control scenarios are reported separately in the case-level CSV.\n\n")
        failures = [row for row in rows if not row["task_success"] or not row["tool_selection_correct"] or not row["intent_correct"]]
        if failures:
            stream.write("## Scenarios needing review\n\n")
            for row in failures:
                stream.write(f"- `{row['id']}` — intents {row['predicted_intents']} / expected {row['expected_intents']}; statuses {row['actual_statuses']} / expected {row['expected_statuses']}\n")
        else:
            stream.write("All annotated scenarios matched their expected intents, tool plans and execution outcomes in this run.\n")
    return {**payload, "json": str(json_path), "csv": str(csv_path), "markdown": str(md_path)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmark_agent")
    parser.add_argument("--nlu-mode", default="Rule-based", choices=MODES)
    parser.add_argument("--repetitions", type=int, default=1)
    args = parser.parse_args()
    report = evaluate(args.output, nlu_mode=args.nlu_mode, repetitions=args.repetitions)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
