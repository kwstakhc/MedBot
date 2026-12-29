"""Sequential, guarded tool-use orchestration with explicit dependencies."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Optional

from src.audit import write_audit_log
from src.tools.registry import build_registry


@dataclass(frozen=True)
class StepCondition:
    source_step: int
    field: str
    operator: str
    value: int


@dataclass
class ToolStep:
    tool: str
    params: dict[str, Any] = field(default_factory=dict)
    # Preserve the earlier simple sequential API.
    requires_previous_success: bool = True
    # Backward-compatible condition against the live world inventory.
    minimum_stock: Optional[int] = None
    # Typed result condition and explicit data dependencies.
    condition: Optional[StepCondition] = None
    depends_on: tuple[int, ...] = ()
    input_bindings: dict[str, dict[str, Any]] = field(default_factory=dict)
    report_minimum_stock: Optional[int] = None


class HospitalAgent:
    def __init__(self, registry=None, store=None):
        self.registry = registry or build_registry()
        self.store = store

    @staticmethod
    def _meets_condition(condition: StepCondition, results: list[dict[str, Any]]) -> bool:
        if condition.source_step < 0 or condition.source_step >= len(results):
            return False
        source = results[condition.source_step]
        if source.get("status") != "success":
            return False
        value = (source.get("data") or {}).get(condition.field)
        if type(value) not in (int, float):
            return False
        if condition.operator == "gte":
            return value >= condition.value
        if condition.operator == "gt":
            return value > condition.value
        if condition.operator == "lt":
            return value < condition.value
        if condition.operator == "lte":
            return value <= condition.value
        if condition.operator == "eq":
            return value == condition.value
        return False

    @staticmethod
    def _restore_object(target, snapshot) -> None:
        target.__dict__.clear()
        target.__dict__.update(copy.deepcopy(snapshot.__dict__))

    def execute_steps(self, steps, world, context, *, dry_run=False):
        results: list[dict[str, Any]] = []
        for index, step in enumerate(steps):
            failed_dependencies = [
                source for source in step.depends_on
                if source >= len(results) or results[source].get("status") != "success"
            ]
            if failed_dependencies or (index and step.requires_previous_success and results[-1].get("status") != "success"):
                results.append({"status": "skipped", "trace": ["Το βήμα παραλείφθηκε επειδή εξαρτάται από ενέργεια που δεν ολοκληρώθηκε."],
                                "planner_trace": [f"Βήμα {index + 1}: παραλείφθηκε λόγω αποτυχίας εξάρτησης."]})
                continue

            if step.condition and not self._meets_condition(step.condition, results):
                results.append({"status": "skipped", "trace": ["Δεν ικανοποιείται η συνθήκη του σχεδίου."],
                                "planner_trace": [f"Βήμα {index + 1}: η συνθήκη από το βήμα {step.condition.source_step + 1} είναι ψευδής."]})
                continue

            if step.minimum_stock is not None:
                obj = world.objects.get(step.params.get("object_id"))
                if obj is None or obj.total_quantity < step.minimum_stock:
                    results.append({"status": "skipped", "trace": ["Δεν ικανοποιείται η συνθήκη διαθεσιμότητας."],
                                    "planner_trace": [f"Βήμα {index + 1}: απαιτούνται τουλάχιστον {step.minimum_stock} τεμ."]})
                    continue

            params = dict(step.params)
            binding_error = None
            for name, binding in step.input_bindings.items():
                source_index = binding.get("source_step")
                field_name = binding.get("field")
                if not isinstance(source_index, int) or source_index < 0 or source_index >= len(results):
                    binding_error = "Δεν βρέθηκε το ενδιάμεσο αποτέλεσμα που απαιτεί το βήμα."
                    break
                source_data = results[source_index].get("data") or {}
                if field_name not in source_data:
                    binding_error = "Το προηγούμενο εργαλείο δεν επέστρεψε την απαιτούμενη παράμετρο."
                    break
                params[name] = source_data[field_name]
            if binding_error:
                results.append({"status": "clarification_required", "trace": [binding_error]})
                continue

            spec = self.registry.get(step.tool)
            if spec is None:
                result = {"status": "blocked", "trace": ["Άγνωστο εργαλείο."]}
            else:
                snapshot = copy.deepcopy(world) if spec.mutates else None
                context_snapshot = copy.deepcopy(context) if spec.mutates else None
                result = self.registry.execute(step.tool, params, world, context)
                if result.get("status") == "success" and self.store is not None and not dry_run:
                    try:
                        if spec.mutates and hasattr(self.store, "commit_execution"):
                            self.store.commit_execution(world, step.tool, params, result)
                        elif spec.mutates:
                            self.store.save_world(world)
                            self.store.record_execution(step.tool, params, result)
                        else:
                            self.store.record_execution(step.tool, params, result)
                    except Exception:
                        if snapshot is not None:
                            self._restore_object(world, snapshot)
                            self._restore_object(context, context_snapshot)
                        result = {"status": "error", "trace": ["Η αποθήκευση της ενέργειας απέτυχε· η αλλαγή ακυρώθηκε."],
                                  "user_message": "Δεν αποθηκεύτηκε η ενέργεια. Η αλλαγή κατάστασης ακυρώθηκε."}
                elif self.store is not None and not dry_run:
                    try:
                        self.store.record_execution(step.tool, params, result)
                    except Exception:
                        result.setdefault("planner_trace", []).append("Δεν ήταν δυνατή η εγγραφή του συμβάντος στο SQLite.")

            if (not dry_run and result.get("status") == "success"
                    and step.tool == "inventory.fetch"):
                try:
                    role = world.agents.get("user").role if world.agents.get("user") else "unknown"
                    allocations = (result.get("data") or {}).get("allocations", [])
                    for allocation in allocations:
                        write_audit_log(role, "FETCH", params.get("object_id"),
                                        allocation["batch_id"], allocation["quantity"], "SUCCESS")
                except Exception:
                    result.setdefault("planner_trace", []).append("Η δευτερεύουσα audit.log εγγραφή απέτυχε· το SQLite event διατηρήθηκε.")

            result = dict(result)
            result.setdefault("tool", step.tool)
            result.setdefault("parameters", params)
            result.setdefault("planner_trace", []).append(f"Επιλέχθηκε εργαλείο: {step.tool}.")
            result["step_index"] = index

            if step.report_minimum_stock is not None and result.get("status") == "success":
                data = result.get("data") or {}
                available = data.get("quantity")
                if isinstance(available, (int, float)):
                    enough = available >= step.report_minimum_stock
                    result["user_message"] = (
                        f"Υπάρχουν {available} τεμ. {data.get('name', 'του αντικειμένου')}. "
                        f"Επάρκεια για {step.report_minimum_stock} τεμ.: {'Ναι' if enough else 'Όχι'}."
                    )
                    data["requested_threshold"] = step.report_minimum_stock
                    data["sufficient"] = enough
                    result["data"] = data
            results.append(result)
        return results

    def execute_resolved(self, resolved, world, context, authorization=False):
        """Convert grounded NLU actions into registry-selected tool steps."""
        errors = [item.get("error") for item in resolved if item.get("error")]
        if errors:
            first_error = errors[0]
            blocked_results = []
            for item in resolved:
                req = item.get("action_req") or {}
                try:
                    selected = self.registry.select(req.get("action")).name if req.get("action") else None
                except KeyError:
                    selected = None
                if item.get("error"):
                    blocked_results.append({"status": "clarification_required", "trace": [item["error"]],
                                            "user_message": item["error"], "tool": selected,
                                            "planner_trace": ([f"Επιλέχθηκε εργαλείο: {selected}; εκτέλεση ανεστάλη μέχρι τη διευκρίνιση."]
                                                              if selected else [])})
                else:
                    blocked_results.append({"status": "skipped", "trace": ["Δεν εκτελέστηκε σχέδιο που χρειάζεται διευκρίνιση."],
                                            "tool": selected})
            return blocked_results

        steps: list[ToolStep] = []
        for index, item in enumerate(resolved):
            req = item.get("action_req") or {}
            try:
                spec = self.registry.select(req.get("action"))
            except KeyError:
                return [{"status": "blocked", "trace": ["Δεν υπάρχει καταχωρημένο εργαλείο για την ενέργεια."]}]
            allowed = set(spec.schema()["properties"])
            params = {key: value for key, value in req.items() if key in allowed and value is not None}
            if authorization:
                params["auth_provided"] = True
            condition_data = item.get("condition")
            condition = StepCondition(**condition_data) if condition_data else None
            bindings = item.get("input_bindings") or {}
            dependencies = set(item.get("depends_on") or ())
            if condition:
                dependencies.add(condition.source_step)
            steps.append(ToolStep(
                tool=spec.name,
                params=params,
                requires_previous_success=index > 0,
                condition=condition,
                depends_on=tuple(sorted(dependencies)),
                input_bindings=bindings,
                report_minimum_stock=item.get("report_minimum_stock"),
            ))
        return self.execute_steps(steps, world, context)
