"""Single-call LLM tool planner; proposals are validated before shared execution."""
from __future__ import annotations

import copy
import json
import os
import re
import time
import unicodedata
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from src.anonymize_log import redact_patient_info
from src.gemini import DEFAULT_MODEL, MissingGeminiKey, create_client, generate_with_fallback
from src.agent import HospitalAgent, StepCondition, ToolStep


class PlanCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_step: int = Field(ge=0)
    field: str = Field(pattern=r"^quantity$")
    operator: str = Field(pattern=r"^(gte|gt|lt|lte|eq)$")
    value: int = Field(ge=0)


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[int] = Field(default_factory=list)
    input_bindings: dict[str, dict[str, Any]] = Field(default_factory=dict)
    condition: Optional[PlanCondition] = None
    report_minimum_stock: Optional[int] = Field(default=None, ge=0)


class Interpretation(BaseModel):
    """Semantic predictions for evaluation only. Never used to authorize actions."""
    model_config = ConfigDict(extra="forbid")
    intent: Optional[str] = None
    slots: dict[str, str | bool | None] = Field(default_factory=dict)


class SingleLLMPlan(BaseModel):
    interpretations: list[Interpretation] = Field(default_factory=list, max_length=8)
    model_config = ConfigDict(extra="forbid")
    clarification_required: bool = False
    clarification_message: Optional[str] = None
    steps: list[PlanStep] = Field(default_factory=list, max_length=8)


class StructuredOutputError(ValueError):
    def __init__(self, message: str, raw_output: str):
        super().__init__(message)
        self.raw_output = raw_output


class SingleLLMAgent:
    """Ask Gemini for explicit registered tool names and parameters."""

    _MUTATION_CUES = {
        "inventory.fetch": ("φερ", "φερε", "παρε", "παρτε", "παρετε", "μεταφερ", "bring", "fetch", "take", "transfer"),
        "inventory.give": ("δωσ", "παραδωσ", "παραδιδ", "hand", "deliver", "give to"),
        "inventory.place": ("τοποθετησ", "βαλ", "αφησ", "επιστρεψ", "put", "place", "return"),
        "inventory.open": ("ανοιξ", "open"),
        "inventory.close": ("κλεισ", "close"),
    }

    _NUMBER_WORDS = {
        "ενα": 1, "ενας": 1, "μια": 1, "μιας": 1, "one": 1,
        "δυο": 2, "δυο": 2, "two": 2,
        "τρια": 3, "τρεις": 3, "τρια": 3, "three": 3,
        "τεσσερα": 4, "τεσσερις": 4, "four": 4,
        "πεντε": 5, "five": 5, "εξι": 6, "six": 6,
        "εφτα": 7, "επτα": 7, "seven": 7,
        "οκτω": 8, "οχτω": 8, "eight": 8,
        "εννεα": 9, "εννια": 9, "nine": 9,
        "δεκα": 10, "ten": 10, "εντεκα": 11, "eleven": 11,
        "δωδεκα": 12, "twelve": 12, "δεκατρια": 13,
        "δεκατεσσερα": 14, "δεκαπεντε": 15, "δεκαεξι": 16,
        "δεκαεπτα": 17, "δεκαοκτω": 18, "δεκαεννεα": 19,
        "εικοσι": 20, "twenty": 20, "τριαντα": 30, "thirty": 30,
        "σαραντα": 40, "forty": 40, "πενηντα": 50, "fifty": 50,
        "εξηντα": 60, "sixty": 60, "εβδομηντα": 70, "seventy": 70,
        "ογδοντα": 80, "eighty": 80, "ενενητα": 90, "ninety": 90,
        "εκατο": 100, "hundred": 100,
    }

    _TOOL_PARAM_KEYS = {
        "inventory.fetch": ("object_id", "quantity", "exclude_expired",
                            "excluded_size", "excluded_state"),
        "inventory.give": ("object_id", "quantity", "concomitant_medications"),
        "inventory.place": ("object_id", "quantity"),
        "inventory.check_stock": ("object_id", "object_ids", "location"),
        "inventory.locate": ("object_id",),
        "inventory.inspect": ("object_id",),
        "inventory.open": ("object_id",),
        "inventory.close": ("object_id",),
    }
    _TOOL_DESCRIPTIONS = {
        "inventory.fetch": "Μεταφέρει απόθεμα στον χρήστη. Απαιτούνται object_id και ρητή θετική quantity· αλλάζει απόθεμα και κατοχή. Μην το επιλέγετε για ερώτηση ή έλεγχο.",
        "inventory.give": "Παραδίδει αντικείμενο που ήδη κρατά ο χρήστης. Απαιτούνται object_id και ρητή θετική quantity· αλλάζει κατοχή. Μην το επιλέγετε για λήψη νέου αποθέματος.",
        "inventory.place": "Τοποθετεί αντικείμενο που ήδη κρατά ο χρήστης στην τρέχουσα ζώνη. Απαιτούνται object_id και ρητή θετική quantity· αλλάζει απόθεμα και κατοχή.",
        "inventory.check_stock": "Επιστρέφει ποσότητα ανά ζώνη ή συνολικά. Απαιτεί object_id ή object_ids· location είναι προαιρετική και πρέπει να αναφέρεται. Δεν αλλάζει κατάσταση· δεν απαντά πού βρίσκεται.",
        "inventory.locate": "Επιστρέφει τις ζώνες όπου υπάρχει διαθέσιμο object_id. Δεν επιστρέφει πλήθος και δεν αλλάζει κατάσταση.",
        "inventory.inspect": "Επιστρέφει όνομα, συνολική ποσότητα και ημερομηνίες λήξης ενός object_id. Δεν αλλάζει κατάσταση.",
        "inventory.open": "Ανοίγει καταχωρισμένο περιέκτη. Απαιτεί object_id και αλλάζει κατάσταση.",
        "inventory.close": "Κλείνει καταχωρισμένο περιέκτη. Απαιτεί object_id και αλλάζει κατάσταση.",
    }

    def __init__(self, model: Optional[str] = None, client=None, timeout: Optional[float] = None):
        self.model = model or os.getenv("MEDBOT_SINGLE_LLM_MODEL", DEFAULT_MODEL)
        self.client = client
        self._gemini = None
        self.timeout = timeout

    @staticmethod
    def _catalog(world) -> list[dict[str, Any]]:
        return [
            {"id": obj.id, "name": obj.name, "size": obj.size}
            for obj in world.objects.values()
        ]

    @staticmethod
    def _tool_context(agent: HospitalAgent, world) -> list[dict[str, Any]]:
        tools = []
        # Build a compact, tool-specific view from the actual registry. The registry
        # uses a broad shared schema internally; repeating that schema for every tool
        # needlessly filled the small model's context window.
        for registered in agent.registry.list_tools():
            name = registered["name"]
            spec = agent.registry.get(name)
            if spec is None:
                continue
            all_properties = spec.schema()["properties"]
            properties = {key: all_properties[key] for key in SingleLLMAgent._TOOL_PARAM_KEYS.get(name, ())}
            if name == "inventory.check_stock":
                properties["location"] = {**properties["location"], "enum": sorted(world.zones)}
            parameters = {
                "type": "object",
                "properties": properties,
                "required": list(spec.required),
                "additionalProperties": False,
            }
            if name == "inventory.check_stock":
                parameters["requires_one_of"] = [["object_id"], ["object_ids"]]
            tools.append({
                "name": name,
                "description": SingleLLMAgent._TOOL_DESCRIPTIONS.get(name, registered["description"]),
                "parameters": parameters,
            })
        return tools

    def _get_client(self):
        if self.client is None:
            self._gemini = create_client(self.timeout)
            self.client = self._gemini.models
        return self.client

    def propose(self, utterance: str, world, context, agent: HospitalAgent, attempts=None) -> tuple[SingleLLMPlan, dict[str, Any]]:
        """Return a validated plan and call metadata; this method never executes it."""
        tools = self._tool_context(agent, world)
        prompt_context = {
            "catalog": self._catalog(world),
            "valid_zones": sorted(world.zones),
            **context.model_context(),
            "tools": tools,
        }
        system = (
            "You are MedBot's single-call Greek hospital inventory tool planner. "
            "When awaiting clarification, interpret the current request as a reply to the pending question. "
            "If the user cancels or changes the task, follow their latest instruction. "
            "Interpret the user request and return ONLY JSON matching the supplied schema. "
            "Always include interpretations, one per requested action in order, even during clarification. "
            "Predict semantic intent directly from the request (FETCH, GIVE, PLACE, OPEN, CLOSE, "
            "CHECK_STOCK, LOCATE, INSPECT or null for out of scope), separately from tool selection. "
            "For each interpretation give slots only for explicit mentions: noun (canonical Greek catalog "
            "name), size, state, location, pronoun (true for anaphora), excluded_size, excluded_state. "
            "Omit missing slots. These annotations do not execute actions. "
            "Choose tool names explicitly from tools; never return Python or free-form tool names. "
            "Use catalog IDs exactly. Never invent IDs, quantities, authorization, roles, or policy decisions. "
            "Tool distinction: for 'πού βρίσκεται', 'πού είναι', 'σε ποια ζώνη' or 'where is', choose "
            "inventory.locate and return locations. For 'πόσα/πόσες', 'πόση ποσότητα' or availability, "
            "choose inventory.check_stock. A location question is not a stock-count question. "
            "A stock-count question asks you to retrieve the quantity currently in inventory. "
            "Never ask the user how many units they want checked for inventory.check_stock. "
            "The tool returns the count. Ask the user for a count only when a quantity-changing "
            "tool such as inventory.fetch, inventory.give or inventory.place needs one. "
            "For a location-only request, return exactly one inventory.locate step and no stock-check step. "
            "Example: 'Πού βρίσκεται η Παρακεταμόλη;' -> exactly one inventory.locate step with object_id paracetamol. "
            "Example: 'Πόση Παρακεταμόλη έχουμε;' -> one inventory.check_stock step with object_id paracetamol. "
            "For Greek requests 'φέρε μου' or 'πάρε από το απόθεμα', choose inventory.fetch (move stock "
            "to the user). Choose inventory.give only when the user asks to hand over an item already held. "
            "Do not add unrequested steps or objects. Each object_id must be grounded in the request or "
            "an unambiguous dialogue reference. If the user names an item outside the catalog, clarify; "
            "never substitute another item. For quantity-changing tools, a size such as 5ml is not a quantity. "
            "If no explicit count is stated or safely resolved from context for a quantity-changing tool, "
            "ask for the count and return no steps. "
            "For inventory.check_stock, omit the location parameter unless the user explicitly names one of "
            "valid_zones; when present, copy that Greek zone name exactly. Never use generic values such as "
            "'inventory' as a location. Omitting location means check the total across every zone. "
            "Do not claim an action succeeded. For ambiguous, unknown, or missing required information, "
            "set clarification_required=true, provide a natural Greek clarification_message, and return no steps. "
            "For multi-action requests, preserve order and use zero-based dependencies. A condition belongs "
            "to the action it gates, never to the earlier check itself. The first step cannot have a condition. "
            "For every conditioned step, source_step must be an earlier step and must also appear in depends_on. "
            "Example: 'Έλεγξε αν υπάρχουν τουλάχιστον 10 σύριγγες των 5ml και, αν υπάρχουν, φέρε μου 3.' "
            "Plan exactly two steps: step 0 inventory.check_stock with params {object_id:siringa_5ml}, "
            "no condition; step 1 inventory.fetch with params {object_id:siringa_5ml,quantity:3}, "
            "depends_on [0], condition {source_step:0,field:quantity,operator:gte,value:10}. "
            "Do not select inventory.give for this example. Conditions use numeric quantity. "
            "Example: 'Βρες πού βρίσκεται η παρακεταμόλη, έλεγξε τη συνολική διαθεσιμότητά της και πες "
            "αν επαρκεί για 5 τεμάχια.' -> locate paracetamol, then check_stock paracetamol with "
            "report_minimum_stock 5; do not put an execution condition on either read-only step. "
            "Example: 'Φέρε μου σύριγγες 5ml.' -> clarification_required=true; a size is not a count. "
            "The system will validate and execute "
            "all proposed steps with deterministic safety rules. No medical advice."
        )
        user = json.dumps({"request": redact_patient_info(utterance), **prompt_context}, ensure_ascii=False)
        started = time.perf_counter()
        attempts = [] if attempts is None else attempts
        response = generate_with_fallback(
            self._get_client(), attempts=attempts,
            model=self.model,
            contents=user,
            config={
                "system_instruction": system + "\nPlan schema: " + json.dumps(SingleLLMPlan.model_json_schema()),
                "response_mime_type": "application/json",
                "temperature": 0,
            },
        )
        elapsed = (time.perf_counter() - started) * 1000
        content = response.text or ""
        try:
            plan = SingleLLMPlan.model_validate_json(content)
        except Exception as exc:
            raise StructuredOutputError(type(exc).__name__, str(content)) from exc
        raw_plan = plan.model_dump(mode="json")
        return plan, {
            "architecture": "Single LLM Agent",
            "model": attempts[-1]["responded"],
            "attempts": attempts,
            "llm_calls": len(attempts),
            "llm_latency_ms": round(elapsed, 3),
            "input_tokens": getattr(response.usage_metadata, "prompt_token_count", None),
            "output_tokens": getattr(response.usage_metadata, "candidates_token_count", None),
            "provided_tools": [tool["name"] for tool in tools],
            "raw_plan": raw_plan,
            "plan": raw_plan,
        }

    @staticmethod
    def _validate_plan(plan: SingleLLMPlan, world, registry, utterance: str = "",
                       context=None, authorization: bool = False) -> Optional[str]:
        if plan.clarification_required:
            if plan.steps:
                return "Η πρόταση ζητά διευκρίνιση αλλά περιέχει ενέργειες."
            return None
        if not plan.steps:
            return "Το μοντέλο δεν επέστρεψε ενέργεια ή αίτημα διευκρίνισης."
        for index, step in enumerate(plan.steps):
            spec = registry.get(step.tool)
            if spec is None:
                return f"Άγνωστο εργαλείο: {step.tool}."
            if "auth_provided" in step.params:
                return "Το μοντέλο δεν επιτρέπεται να ορίζει δικαιώματα πρόσβασης."
            advertised = set(SingleLLMAgent._TOOL_PARAM_KEYS.get(step.tool, ()))
            if "fallback_object_id" in step.params:
                return "Δεν επιτρέπεται αυτόματη αντικατάσταση ζητημένου αντικειμένου."
            if any(key not in advertised for key in step.params):
                return "Το σχέδιο περιέχει παράμετρο που δεν προσφέρεται από το επιλεγμένο εργαλείο."
            allowed = spec.schema()["properties"]
            if any(key not in allowed for key in step.params):
                return "Το σχέδιο περιέχει παράμετρο που δεν επιτρέπεται για το εργαλείο."
            for key, value in step.params.items():
                definition = allowed[key]
                kind = definition.get("type")
                if kind == "string" and not isinstance(value, str):
                    return f"Η παράμετρος {key} έχει λανθασμένο τύπο."
                if kind == "integer" and type(value) is not int:
                    return f"Η παράμετρος {key} πρέπει να είναι ακέραιος."
                if kind == "boolean" and type(value) is not bool:
                    return f"Η παράμετρος {key} πρέπει να είναι λογική τιμή."
                if kind == "array":
                    if not isinstance(value, list):
                        return f"Η παράμετρος {key} πρέπει να είναι λίστα."
                    item_type = definition.get("items", {}).get("type")
                    if item_type == "string" and any(not isinstance(part, str) for part in value):
                        return f"Η λίστα {key} περιέχει τιμή λανθασμένου τύπου."
                if "minimum" in definition and value < definition["minimum"]:
                    return f"Η παράμετρος {key} είναι μικρότερη από το επιτρεπτό όριο."
            missing_required = [key for key in spec.required if step.params.get(key) is None]
            if "quantity" in missing_required:
                return "Ποια ποσότητα θέλετε; Χρειάζεται διευκρίνιση."
            if missing_required:
                return "Λείπει υποχρεωτικό αντικείμενο. Χρειάζεται διευκρίνιση."
            if spec.intent in ("FETCH", "GIVE", "PLACE") and "quantity" not in step.params:
                return "Ποια ποσότητα θέλετε; Χρειάζεται διευκρίνιση."
            if spec.intent == "CHECK_STOCK" and not (step.params.get("object_id") or step.params.get("object_ids")):
                return "Ποιο αντικείμενο θέλετε να ελέγξω; Χρειάζεται διευκρίνιση."
            for key in ("object_id", "fallback_object_id"):
                if key in step.params and step.params[key] not in world.objects:
                    return "Δεν αναγνωρίστηκε το αντικείμενο. Παρακαλώ διευκρινίστε."
            if (spec.intent == "CHECK_STOCK" and "location" in step.params
                    and step.params["location"] not in world.zones):
                return "Δεν αναγνωρίστηκε η τοποθεσία. Επιλέξτε μία από τις διαθέσιμες ζώνες ή ζητήστε συνολικό απόθεμα."
            ids = step.params.get("object_ids", [])
            if ids and (not isinstance(ids, list) or any(object_id not in world.objects for object_id in ids)):
                return "Η λίστα περιέχει άγνωστο αντικείμενο. Παρακαλώ διευκρινίστε."
            if "quantity" in step.params and (type(step.params["quantity"]) is not int or step.params["quantity"] < 1):
                return "Η ποσότητα πρέπει να είναι θετικός ακέραιος."
            if step.report_minimum_stock is not None and spec.intent != "CHECK_STOCK":
                return "Το όριο αναφοράς διαθεσιμότητας επιτρέπεται μόνο στο inventory.check_stock."
            if step.report_minimum_stock is not None and utterance and not SingleLLMAgent._mentions_report_threshold(
                    step.report_minimum_stock, utterance):
                return "Το όριο αναφοράς δεν τεκμηριώνεται από την εντολή."
            if step.condition is not None and utterance and not SingleLLMAgent._mentions_execution_threshold(
                    step.condition.value, utterance):
                return "Η συνθήκη εκτέλεσης δεν τεκμηριώνεται ως ρητός όρος της εντολής."
            if any(type(dep) is not int or dep < 0 or dep >= index for dep in step.depends_on):
                return "Μη έγκυρη εξάρτηση βημάτων."
            if step.condition:
                source_index = step.condition.source_step
                if source_index >= index:
                    return "Η συνθήκη πρέπει να βασίζεται σε προηγούμενο βήμα."
                if source_index not in step.depends_on:
                    return "Το βήμα δεν δηλώνει ρητά την εξάρτηση της συνθήκης."
                source_spec = registry.get(plan.steps[source_index].tool)
                if source_spec is None or step.condition.field not in source_spec.result_fields:
                    return "Η συνθήκη αναφέρεται σε πεδίο που δεν επιστρέφεται από το προηγούμενο εργαλείο."
                source_ids = {
                    plan.steps[source_index].params.get("object_id"),
                    *plan.steps[source_index].params.get("object_ids", []),
                }
                target_id = step.params.get("object_id")
                if target_id and source_ids and target_id not in source_ids:
                    return "Η συνθήκη αποθέματος αφορά διαφορετικό αντικείμενο από το επόμενο βήμα."
            for target, binding in step.input_bindings.items():
                if target not in allowed or target == "auth_provided":
                    return "Η σύνδεση ενδιάμεσου αποτελέσματος αφορά μη επιτρεπτή παράμετρο."
                source = binding.get("source_step")
                field = binding.get("field")
                if type(source) is not int or source < 0 or source >= index:
                    return "Μη έγκυρη σύνδεση ενδιάμεσου αποτελέσματος."
                if source not in step.depends_on or target in step.params:
                    return "Η σύνδεση ενδιάμεσου αποτελέσματος δεν δηλώνεται σωστά στις εξαρτήσεις."
                source_spec = registry.get(plan.steps[source].tool)
                if source_spec is None or field not in source_spec.result_fields:
                    return "Η σύνδεση αναφέρεται σε πεδίο που δεν επιστρέφεται από το προηγούμενο εργαλείο."

            object_ids = set()
            for key in ("object_id", "fallback_object_id"):
                if step.params.get(key):
                    object_ids.add(step.params[key])
            object_ids.update(step.params.get("object_ids", []))
            for object_id in object_ids:
                obj = world.objects[object_id]
                if (spec.mutates and spec.intent in ("FETCH", "GIVE") and obj.is_controlled
                        and (world.agents.get("user") is None
                             or world.agents["user"].role not in ("doctor", "pharmacist"))):
                    return "Ο ενεργός ρόλος δεν έχει δικαίωμα για τη συγκεκριμένη ελεγχόμενη ουσία."
                if (spec.intent == "GIVE" and obj.is_controlled and not authorization):
                    return "Απαιτείται πρόσθετη εξουσιοδότηση για την παράδοση ελεγχόμενης ουσίας."

        if utterance and context is not None:
            location_error = SingleLLMAgent._validate_location_grounding(
                plan, utterance, world, context
            )
            if location_error:
                return location_error
            grounding_error = SingleLLMAgent._validate_entity_grounding(plan, utterance, world, context)
            if grounding_error:
                return grounding_error
            compatibility_error = SingleLLMAgent._validate_tool_request_compatibility(plan, utterance)
            if compatibility_error:
                return compatibility_error
            quantity_error = SingleLLMAgent._validate_mutation_quantities(plan, utterance, world)
            if quantity_error:
                return quantity_error
        return None

    @staticmethod
    def _normalize_unrequested_locations(plan: SingleLLMPlan, utterance: str, world, context) -> list[str]:
        """Drop model-added optional stock filters that are not grounded in the dialogue."""
        utterance_folded = SingleLLMAgent._normalize_text(utterance)
        explicit_zone = any(SingleLLMAgent._contains_zone(utterance_folded, zone) for zone in world.zones)
        notes = []
        for step in plan.steps:
            if step.tool != "inventory.check_stock" or "location" not in step.params:
                continue
            location = step.params["location"]
            if location not in world.zones:
                continue  # _validate_plan returns a clarification for an unknown zone.
            if (not explicit_zone
                    and not SingleLLMAgent._contains_zone(utterance_folded, location)
                    and location != context.last_mentioned_zone):
                step.params.pop("location")
                notes.append(
                    f"Παραλείφθηκε η μη αναφερθείσα ζώνη «{location}»· ο έλεγχος καλύπτει όλες τις ζώνες."
                )
        return notes

    @staticmethod
    def _validate_location_grounding(plan: SingleLLMPlan, utterance: str, world, context) -> Optional[str]:
        text = SingleLLMAgent._normalize_text(utterance)
        requested_zones = [zone for zone in world.zones
                           if SingleLLMAgent._contains_zone(text, zone)]
        if not requested_zones:
            return None
        if len(requested_zones) > 1:
            return "Η εντολή αναφέρει περισσότερες από μία ζώνες, ενώ ο έλεγχος υποστηρίζει μία κάθε φορά. Διευκρινίστε τη ζώνη."
        requested_zone = requested_zones[0]
        stock_steps = [step for step in plan.steps if step.tool == "inventory.check_stock"]
        if stock_steps and any(step.params.get("location") != requested_zone for step in stock_steps):
            return (
                f"Η εντολή ζητά απόθεμα στη ζώνη «{requested_zone}», αλλά το μοντέλο "
                "δεν διατήρησε αυτή την τοποθεσία. Δεν εκτελέστηκε συνολικός ή άλλος έλεγχος."
            )
        return None

    @staticmethod
    def _normalize_reported_thresholds(plan: SingleLLMPlan, utterance: str) -> list[str]:
        """Turn a check's explicit minimum threshold into a guard on a following fetch."""
        notes = []
        text = SingleLLMAgent._normalize_text(utterance)
        has_conditional_gate = (
            any(cue in text for cue in ("αν", "εφοσον", "εαν", "if", "provided"))
            and any(cue in text for cue in ("τουλαχιστον", "τουλαχισ", "at least", ">=", "gte"))
        )
        for index, check in enumerate(plan.steps[:-1]):
            if check.tool != "inventory.check_stock":
                continue
            next_step = plan.steps[index + 1]
            if next_step.tool != "inventory.fetch":
                continue
            checked_ids = set(check.params.get("object_ids", []))
            if check.params.get("object_id"):
                checked_ids.add(check.params["object_id"])
            fetched_id = next_step.params.get("object_id")
            if not fetched_id or fetched_id not in checked_ids:
                continue
            if not has_conditional_gate:
                continue

            # A small model sometimes attaches the threshold condition to the check
            # itself. A self-reference is invalid; when a matching fetch follows, move
            # that exact gate to the fetch so the mutation cannot run unconditionally.
            if check.condition is not None and check.condition.source_step == index:
                if (check.report_minimum_stock is not None
                        and check.report_minimum_stock != check.condition.value):
                    continue
                threshold = (check.report_minimum_stock
                             if check.report_minimum_stock is not None
                             else check.condition.value)
                check.condition = None
                check.depends_on = [dependency for dependency in check.depends_on
                                    if dependency != index]
                notes.append(f"Η μη έγκυρη συνθήκη του ελέγχου μεταφέρθηκε στο βήμα {index + 2}.")
            elif check.report_minimum_stock is not None:
                threshold = check.report_minimum_stock
            else:
                continue
            if next_step.condition is None:
                next_step.condition = PlanCondition(
                    source_step=index,
                    field="quantity",
                    operator="gte",
                    value=threshold,
                )
                if index not in next_step.depends_on:
                    next_step.depends_on.append(index)
                notes.append(
                    f"Το fetch εξαρτάται από διαθεσιμότητα τουλάχιστον {threshold} τεμ. "
                    f"στο αποτέλεσμα του ελέγχου {index + 1}."
                )
        return notes

    @staticmethod
    def _normalize_read_only_conditions(plan: SingleLLMPlan, utterance: str, registry) -> list[str]:
        """Keep reporting thresholds on stock results, not as execution gates."""
        notes = []
        report_language = any(cue in SingleLLMAgent._normalize_text(utterance) for cue in (
            "επαρκει", "αρκετο", "αρκετη", "sufficient", "enough", "τουλαχιστον", "at least",
        ))
        has_mutation = any((registry.get(step.tool) and registry.get(step.tool).mutates)
                           for step in plan.steps)
        for index, step in enumerate(plan.steps):
            if step.condition is None:
                continue
            if has_mutation:
                continue

            is_self_condition = step.condition.source_step == index
            if not report_language and is_self_condition:
                step.condition = None
                step.depends_on = [dependency for dependency in step.depends_on
                                   if dependency != index]
                notes.append(
                    f"Αφαιρέθηκε μη εκτελέσιμη αυτοαναφορική συνθήκη από το πληροφοριακό "
                    f"βήμα {index + 1}; δεν προέκυψε όριο αναφοράς από αυτήν."
                )
                continue
            if not report_language:
                continue

            target = None
            if report_language:
                target_id = step.params.get("object_id")
                candidate_indexes = ([index] if step.tool == "inventory.check_stock"
                                     else range(index + 1, len(plan.steps)))
                for candidate_index in candidate_indexes:
                    candidate = plan.steps[candidate_index]
                    if candidate.tool != "inventory.check_stock":
                        continue
                    candidate_ids = set(candidate.params.get("object_ids", []))
                    if candidate.params.get("object_id"):
                        candidate_ids.add(candidate.params["object_id"])
                    if target_id and target_id in candidate_ids:
                        target = candidate
                        break

            threshold = step.condition.value
            step.condition = None
            step.depends_on = [dependency for dependency in step.depends_on
                               if dependency != index]
            if target is not None:
                if target.report_minimum_stock not in (None, threshold):
                    plan.clarification_required = True
                    plan.clarification_message = (
                        "Το σχέδιο περιέχει δύο διαφορετικά όρια διαθεσιμότητας. "
                        "Παρακαλώ διευκρινίστε ποιο όριο θέλετε."
                    )
                    notes.append(
                        f"Δεν μεταφέρθηκε ασύμβατο όριο από το βήμα {index + 1}."
                    )
                else:
                    target.report_minimum_stock = threshold
                    notes.append(
                        f"Το όριο {threshold} μεταφέρθηκε σε report_minimum_stock του "
                        "ελέγχου διαθεσιμότητας· δεν χρησιμοποιείται για να παραλειφθεί πληροφοριακό βήμα."
                    )
            else:
                notes.append(
                    f"Αφαιρέθηκε μη έγκυρη συνθήκη από πληροφοριακό βήμα {index + 1}; "
                    "δεν εφαρμόστηκε ως φραγμός εκτέλεσης."
                )
        return notes

    @staticmethod
    def _has_explicit_mutation_cue(tool_name: str, utterance: str) -> bool:
        normalized = SingleLLMAgent._normalize_text(utterance)
        words = re.findall(r"[a-zα-ω0-9]+", normalized)
        cues = SingleLLMAgent._MUTATION_CUES.get(tool_name, ())
        for cue in cues:
            if " " in cue:
                if cue in normalized:
                    return True
            elif any(
                word.startswith(cue)
                and (cue.isascii() or len(word) <= len(cue) + 3)
                for word in words
            ):
                return True
        return False

    @staticmethod
    def _normalize_text(text: str) -> str:
        decomposed = unicodedata.normalize("NFD", text.casefold())
        return "".join(char for char in decomposed if unicodedata.category(char) != "Mn").replace("ς", "σ")

    @staticmethod
    def _contains_term(text: str, term: str) -> bool:
        term = SingleLLMAgent._normalize_text(term).strip()
        if not term:
            return False
        pattern = re.escape(term).replace(r"\ ", r"\s+")
        return re.search(rf"(?<!\w){pattern}(?!\w)", text) is not None

    @staticmethod
    def _contains_zone(text: str, zone: str) -> bool:
        normalized_zone = SingleLLMAgent._normalize_text(zone)
        if SingleLLMAgent._contains_term(text, normalized_zone):
            return True
        if re.fullmatch(r"[α-ω]+", normalized_zone):
            stem = re.sub(r"(ης|ου|ων|ες|ος|η|α|ο|ι)$", "", normalized_zone)
            if len(stem) >= 4:
                return re.search(rf"(?<!\w){re.escape(stem)}[α-ω]{{0,3}}(?!\w)", text) is not None
        return False

    @staticmethod
    def _mentioned_object_ids(utterance: str, world, context) -> set[str]:
        """Find catalog entities named by the user; this validates, never selects, tools."""
        text = SingleLLMAgent._normalize_text(utterance)
        mentioned: set[str] = set()
        normalized_zones = {SingleLLMAgent._normalize_text(zone) for zone in world.zones}
        for object_id, obj in world.objects.items():
            terms = [obj.name, object_id, *obj.aliases]
            for term in terms:
                normalized_term = SingleLLMAgent._normalize_text(term)
                # An existing alias overlaps with the Pharmacy location. Do not
                # mistake that location mention for a request for a first-aid kit.
                if normalized_term in normalized_zones:
                    continue
                if SingleLLMAgent._contains_term(text, normalized_term):
                    mentioned.add(object_id)
                    break
                # Greek inflectional endings are not exhaustive in aliases.json.
                # Accept a conservative, long lexical stem for names/aliases.
                if re.fullmatch(r"[α-ω]+", normalized_term) and len(normalized_term) >= 6:
                    stem = re.sub(r"(ης|ου|ων|ες|ος|η|α|ο|ι)$", "", normalized_term)
                    if len(stem) >= 5 and re.search(rf"(?<!\w){re.escape(stem)}[α-ω]{{0,3}}(?!\w)", text):
                        mentioned.add(object_id)
                        break

        # A size is a disambiguating entity parameter (e.g. 5ml vs 1ml).
        by_name: dict[str, set[str]] = {}
        for object_id in mentioned:
            name = SingleLLMAgent._normalize_text(world.objects[object_id].name)
            by_name.setdefault(name, set()).add(object_id)
        for group in by_name.values():
            size_matches = {
                object_id for object_id in group
                if world.objects[object_id].size and SingleLLMAgent._contains_term(
                    text, world.objects[object_id].size
                )
            }
            if size_matches:
                mentioned.difference_update(group - size_matches)

        context_cues = (
            "εκεινο", "εκεινα", "αυτο", "αυτα", "το προηγουμενο", "την προηγουμενη",
            "απο εκει", "εκείνο", "those", "that one", "the previous one", "it",
        )
        if not mentioned and any(SingleLLMAgent._contains_term(text, cue) for cue in context_cues):
            mentioned.update(object_id for object_id in context.last_mentioned_objects
                             if object_id in world.objects)
        return mentioned

    @staticmethod
    def _validate_entity_grounding(plan: SingleLLMPlan, utterance: str, world, context) -> Optional[str]:
        mentioned = SingleLLMAgent._mentioned_object_ids(utterance, world, context)
        entity_steps = []
        for index, step in enumerate(plan.steps):
            ids = set()
            for key in ("object_id", "fallback_object_id"):
                value = step.params.get(key)
                if value:
                    ids.add(value)
            ids.update(step.params.get("object_ids", []))
            if ids:
                entity_steps.append((index, ids))

        for index, ids in entity_steps:
            if not mentioned:
                return (
                    f"Το αντικείμενο του βήματος {index + 1} δεν τεκμηριώνεται από την εντολή "
                    "ή το ιστορικό συνομιλίας. Δεν εκτελέστηκε το σχέδιο· διευκρινίστε το αντικείμενο."
                )
            if not ids.issubset(mentioned):
                return (
                    f"Το μοντέλο πρότεινε αντικείμενο που δεν αντιστοιχεί σε ό,τι αναφέρατε "
                    f"(βήμα {index + 1}). Δεν έγινε αντικατάσταση και δεν εκτελέστηκε το σχέδιο."
                )
            if len(ids) == 1:
                object_id = next(iter(ids))
                name = SingleLLMAgent._normalize_text(world.objects[object_id].name)
                siblings = {candidate for candidate in mentioned
                            if SingleLLMAgent._normalize_text(world.objects[candidate].name) == name}
                if len(siblings) > 1:
                    return (
                        f"Η αναφορά σε «{world.objects[object_id].name}» αντιστοιχεί σε "
                        "περισσότερα από ένα μεγέθη ή τύπους. Παρακαλώ διευκρινίστε."
                    )
        return None

    @staticmethod
    def _explicit_mutation_quantity(tool_name: str, utterance: str, world) -> Optional[int]:
        cues = SingleLLMAgent._MUTATION_CUES.get(tool_name, ())
        text = SingleLLMAgent._normalize_text(utterance)
        matches = []
        for cue in cues:
            if " " in cue:
                matches.extend((match.start(), match.end()) for match in
                               re.finditer(re.escape(cue), text))
            else:
                matches.extend((match.start(), match.end()) for match in
                               re.finditer(rf"(?<!\w){re.escape(cue)}[α-ωa-z]*", text))
        if not matches:
            return None
        _, end = min(matches, key=lambda pair: pair[0])
        fragment = re.split(r"[.!?;\n]", text[end:], maxsplit=1)[0]

        # Strip catalog sizes before reading quantity tokens; the 5 in 5ml or
        # 500mg is a product attribute, never a requested number of units.
        size_values = {obj.size for obj in world.objects.values() if obj.size}
        for size in sorted(size_values, key=len, reverse=True):
            normalized_size = SingleLLMAgent._normalize_text(size)
            compact = re.sub(r"\s+", "", normalized_size)
            fragment = re.sub(re.escape(compact), " ", fragment)
            spaced = re.sub(r"(?<=\d)(?=[a-zα-ω])", " ", normalized_size)
            fragment = re.sub(re.escape(spaced), " ", fragment)

        values = [int(match.group(1)) for match in re.finditer(r"(?<!\w)(\d+)(?!\w)", fragment)]
        number_words = {
            SingleLLMAgent._normalize_text(word): value
            for word, value in SingleLLMAgent._NUMBER_WORDS.items()
        }
        for token in re.findall(r"(?<!\w)[α-ωa-z]+(?!\w)", fragment):
            if token in number_words:
                values.append(number_words[token])
        unique_values = set(values)
        return next(iter(unique_values)) if len(unique_values) == 1 else None

    @staticmethod
    def _validate_mutation_quantities(plan: SingleLLMPlan, utterance: str, world) -> Optional[str]:
        for index, step in enumerate(plan.steps):
            if step.tool not in ("inventory.fetch", "inventory.give", "inventory.place"):
                continue
            quantity = SingleLLMAgent._explicit_mutation_quantity(step.tool, utterance, world)
            if quantity is None:
                return (
                    f"Δεν εντοπίστηκε σαφής ποσότητα για το βήμα {index + 1}. "
                    "Η ποσότητα δεν θα υποτεθεί· πόσα τεμάχια θέλετε;"
                )
            if step.params.get("quantity") != quantity:
                return (
                    f"Η ποσότητα που πρότεινε το μοντέλο στο βήμα {index + 1} "
                    "δεν συμφωνεί με την εντολή. Δεν εκτελέστηκε· διευκρινίστε την ποσότητα."
                )
        return None

    @staticmethod
    def _parse_clarification_quantity(utterance: str) -> Optional[int]:
        text = SingleLLMAgent._normalize_text(utterance).strip(" .,!;:")
        number_words = {
            SingleLLMAgent._normalize_text(word): value
            for word, value in SingleLLMAgent._NUMBER_WORDS.items()
        }
        match = re.fullmatch(r"(\d+)(?:\s+(?:τεμαχια|τεμαχιο|μονάδες|μοναδες|pieces|units))?", text)
        if match:
            quantity = int(match.group(1))
            return quantity if quantity > 0 else None
        match = re.fullmatch(
            r"([α-ωa-z]+)(?:\s+(?:τεμαχια|τεμαχιο|μοναδεσ|pieces|units))?", text
        )
        if match:
            quantity = number_words.get(match.group(1))
            return quantity if quantity and quantity > 0 else None
        return None

    @staticmethod
    def _utterance_mentions_integer(value: int, utterance: str) -> bool:
        text = SingleLLMAgent._normalize_text(utterance)
        if re.search(rf"(?<!\w){value}(?!\w)", text):
            return True
        number_words = {
            SingleLLMAgent._normalize_text(word): number
            for word, number in SingleLLMAgent._NUMBER_WORDS.items()
        }
        return any(number == value and SingleLLMAgent._contains_term(text, word)
                   for word, number in number_words.items())

    @staticmethod
    def _mentions_report_threshold(value: int, utterance: str) -> bool:
        text = SingleLLMAgent._normalize_text(utterance)
        report_cues = ("επαρκ", "αρκετ", "τουλαχισ", "at least", "sufficient", "enough", ">=", "gte")
        return (any(cue in text for cue in report_cues)
                and SingleLLMAgent._utterance_mentions_integer(value, utterance))

    @staticmethod
    def _mentions_execution_threshold(value: int, utterance: str) -> bool:
        text = SingleLLMAgent._normalize_text(utterance)
        conditional = any(cue in text for cue in ("αν", "εφοσον", "εαν", "if", "provided"))
        threshold = any(cue in text for cue in ("τουλαχισ", "at least", ">=", "gte"))
        return conditional and threshold and SingleLLMAgent._utterance_mentions_integer(value, utterance)

    @staticmethod
    def _validate_tool_request_compatibility(plan: SingleLLMPlan, utterance: str) -> Optional[str]:
        text = SingleLLMAgent._normalize_text(utterance)
        requested_mutations = {
            tool for tool in SingleLLMAgent._MUTATION_CUES
            if SingleLLMAgent._has_explicit_mutation_cue(tool, utterance)
        }
        proposed_mutations = {step.tool for step in plan.steps
                              if step.tool in SingleLLMAgent._MUTATION_CUES}
        if requested_mutations and not proposed_mutations.intersection(requested_mutations):
            return "Το μοντέλο επέλεξε διαφορετικό τύπο ενέργειας από αυτόν που ζητήσατε. Δεν έγινε εκτέλεση."
        if proposed_mutations and requested_mutations and not proposed_mutations.issubset(requested_mutations):
            return "Το σχέδιο περιέχει μη ζητημένο τύπο μεταβολής. Δεν έγινε εκτέλεση."

        location_cues = (
            "που βρισκεται", "που βρισκονται", "που ειναι", "σε ποια ζωνη",
            "σε ποια τοποθεσια", "where is", "where are", "locate",
        )
        stock_cues = (
            "ποσο", "ποσα", "ποσες", "ποσοτητα", "αποθεμα", "διαθεσιμοτητα",
            "ελεγξε", "ελεγ", "επαρκει", "υπαρχουν", "εχουμε", "how many", "how much",
            "stock", "available",
        )
        location_only = (any(cue in text for cue in location_cues)
                         and not any(cue in text for cue in stock_cues))
        if location_only and any(step.tool != "inventory.locate" for step in plan.steps):
            return (
                "Η εντολή ζητά μόνο τοποθεσία, αλλά το μοντέλο πρότεινε ασύμβατο εργαλείο "
                "ή πρόσθετο βήμα. Η αρχική επιλογή διατηρήθηκε για αξιολόγηση και δεν εκτελέστηκε."
            )
        requested_mutation = bool(requested_mutations)
        stock_question = (any(cue in text for cue in stock_cues)
                          and not location_only and not requested_mutation)
        if stock_question and not any(step.tool == "inventory.check_stock" for step in plan.steps):
            return "Η εντολή ζητά ποσότητα ή διαθεσιμότητα, αλλά το μοντέλο δεν επέλεξε inventory.check_stock. Δεν έγινε εκτέλεση."


        reporting_request = any(cue in text for cue in (
            "επαρκει", "αρκετο", "αρκετη", "sufficient", "enough",
        ))
        if reporting_request and not any(step.tool == "inventory.check_stock" for step in plan.steps):
            return "Η εντολή ζητά έλεγχο επάρκειας, αλλά το σχέδιο δεν περιέχει inventory.check_stock. Δεν έγινε εκτέλεση."
        return None

    @staticmethod
    def _remove_unrequested_mutations(plan: SingleLLMPlan, utterance: str, registry) -> list[str]:
        """Never execute a mutating tool unless the user explicitly requested its action."""
        for index, step in enumerate(plan.steps):
            spec = registry.get(step.tool)
            if spec is None or not spec.mutates:
                continue
            if SingleLLMAgent._has_explicit_mutation_cue(step.tool, utterance):
                continue

            removed = plan.steps[index:]
            plan.steps = plan.steps[:index]
            action_names = ", ".join(item.tool for item in removed)
            note = (
                f"Αφαιρέθηκαν μη ζητημένα βήματα που αλλάζουν την κατάσταση ({action_names}). "
                "Δεν εκτελέστηκε μη ζητημένη μεταβολή."
            )
            if not plan.steps:
                plan.clarification_required = True
                plan.clarification_message = (
                    "Δεν εκτέλεσα αλλαγή στο απόθεμα, επειδή δεν ζητήθηκε ρητά. "
                    "Αν θέλετε μεταφορά, γράψτε για παράδειγμα «Φέρε μου 3 σύριγγες 5ml»."
                )
            return [note]
        return []

    def plan_and_execute(self, utterance: str, world, context, agent: HospitalAgent,
                         authorization: bool = False) -> dict[str, Any]:
        """Propose, validate and execute through the shared HospitalAgent only."""
        effective_utterance = utterance
        pending = getattr(context, "single_llm_pending_plan", None)
        if context.awaiting_clarification and pending:
            quantity = self._parse_clarification_quantity(utterance)
            if quantity is None:
                message = "Χρειάζομαι ρητή θετική ακέραια ποσότητα για να συνεχίσω. Πόσα τεμάχια θέλετε;"
                return {
                    "architecture": "Single LLM Agent", "model": self.model, "llm_calls": 0,
                    "llm_latency_ms": 0.0, "raw_plan": copy.deepcopy(pending["raw_plan"]),
                    "plan": copy.deepcopy(pending["plan"]), "steps": pending["plan"].get("steps", []),
                    "validation_error": message, "results": [{
                        "status": "clarification_required", "user_message": message, "trace": [message],
                    }],
                }
            plan = SingleLLMPlan.model_validate(copy.deepcopy(pending["plan"]))
            mutation_steps = [step for step in plan.steps
                              if step.tool in ("inventory.fetch", "inventory.give", "inventory.place")]
            if len(mutation_steps) != 1:
                message = "Δεν μπορώ να συνδέσω με ασφάλεια την ποσότητα με μία μόνο εκκρεμή ενέργεια. Επαναδιατυπώστε την εντολή."
                return {
                    "architecture": "Single LLM Agent", "model": self.model, "llm_calls": 0,
                    "llm_latency_ms": 0.0, "raw_plan": copy.deepcopy(pending["raw_plan"]),
                    "plan": copy.deepcopy(pending["plan"]), "steps": pending["plan"].get("steps", []),
                    "validation_error": message, "results": [{
                        "status": "clarification_required", "user_message": message, "trace": [message],
                    }],
                }
            mutation_steps[0].params["quantity"] = quantity
            base_request = re.sub(r"[.!?]+\s*$", "", pending["utterance"])
            effective_utterance = f"{base_request} {utterance}"
            metadata = {
                "architecture": "Single LLM Agent", "model": self.model, "llm_calls": 0,
                "llm_latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0,
                "provided_tools": list(pending.get("provided_tools", [])),
                "raw_plan": copy.deepcopy(pending["raw_plan"]),
                "plan": plan.model_dump(mode="json"),
                "clarification_resolved": True,
                "normalization_notes": [
                    f"Η ποσότητα {quantity} προήλθε από τη διευκρίνιση του χρήστη· "
                    "η μη τεκμηριωμένη αρχική ποσότητα του LLM δεν χρησιμοποιήθηκε."
                ],
            }
            context.single_llm_pending_plan = None
            context.awaiting_clarification = False
            context.clarification_intent = None
            context.clarification_object = None
            plan_from_pending = True
        else:
            plan_from_pending = False
            pending_utterance = getattr(context, "pending_utterance", None)
            if context.awaiting_clarification and pending_utterance:
                base_request = pending_utterance.rstrip(" .!?;")
                effective_utterance = f"{base_request} {utterance}"
            try:
                attempts = []
                plan, metadata = self.propose(
                    effective_utterance, world, context, agent, attempts
                )
            except Exception as exc:
                result = {
                    "architecture": "Single LLM Agent", "model": attempts[-1].get("responded", attempts[-1]["model"]) if attempts else self.model,
                    "attempts": attempts, "llm_calls": len(attempts),
                    "llm_error": (type(exc).__name__ if not isinstance(exc, StructuredOutputError)
                                  else str(exc)), "llm_latency_ms": None,
                    "steps": [], "results": [{
                        "status": "error",
                        "user_message": ("Ορίστε το GEMINI_API_KEY για σύνδεση με το Gemini."
                                         if isinstance(exc, MissingGeminiKey) else
                                         "Η επεξεργασία της εντολής από το Gemini απέτυχε. Ελέγξτε τη σύνδεση και την πρόσβαση στο μοντέλο."),
                        "trace": [
                            f"Αποτυχία Single-LLM: {type(exc).__name__}.",
                            str(exc)[:500],
                        ],
                    }],
                }
                if isinstance(exc, StructuredOutputError):
                    result["raw_model_output"] = redact_patient_info(exc.raw_output)
                return result
        if context.pending_utterance:
            context.pending_utterance = None
            context.pending_question = None
            context.awaiting_clarification = False
        normalization_notes = (list(metadata.get("normalization_notes", [])) if plan_from_pending else [])
        normalization_notes.extend(self._normalize_unrequested_locations(
            plan, effective_utterance, world, context
        ))
        normalization_notes.extend(
            self._remove_unrequested_mutations(plan, effective_utterance, agent.registry)
        )
        normalization_notes.extend(self._normalize_reported_thresholds(plan, effective_utterance))
        normalization_notes.extend(self._normalize_read_only_conditions(
            plan, effective_utterance, agent.registry
        ))
        metadata["plan"] = plan.model_dump(mode="json")
        metadata["normalization_notes"] = normalization_notes

        error = self._validate_plan(
            plan, world, agent.registry, utterance=effective_utterance, context=context,
            authorization=authorization,
        )
        if plan.clarification_required or error:
            message = plan.clarification_message if plan.clarification_required else error
            normalized_message = self._normalize_text(message or "")
            clarification = bool(plan.clarification_required) or any(
                self._normalize_text(token) in normalized_message
                for token in ("ποια ποσότητα", "ποιο αντικείμενο", "δεν αναγνωρίστηκε",
                              "περισσότερα από ένα", "δεν εντοπίστηκε σαφής ποσότητα",
                              "χρειάζεται διευκρίνιση", "διευκρινίστε το αντικείμενο")
            )
            if (clarification and not plan.clarification_required and error
                    and "ποσοτητα" in normalized_message
                    and not plan_from_pending):
                mutation_steps = [step for step in plan.steps
                                  if step.tool in ("inventory.fetch", "inventory.give", "inventory.place")]
                if (len(mutation_steps) == 1
                        and self._has_explicit_mutation_cue(mutation_steps[0].tool, utterance)
                        and self._explicit_mutation_quantity(
                            mutation_steps[0].tool, utterance, world
                        ) is None):
                    context.awaiting_clarification = True
                    context.clarification_intent = agent.registry.get(mutation_steps[0].tool).intent
                    context.clarification_object = mutation_steps[0].params.get("object_id")
                    context.single_llm_pending_plan = {
                        "utterance": utterance,
                        "plan": plan.model_dump(mode="json"),
                        "raw_plan": copy.deepcopy(metadata.get("raw_plan", {})),
                        "provided_tools": list(metadata.get("provided_tools", [])),
                    }
            elif plan.clarification_required:
                context.awaiting_clarification = True
                context.pending_utterance = effective_utterance
                context.pending_question = message
            return {**metadata, "validation_error": error, "steps": plan.model_dump(mode="json")["steps"],
                    "results": [{"status": "clarification_required" if clarification else "blocked",
                                 "user_message": message,
                                 "trace": [message or "Παρακαλώ διευκρινίστε την εντολή."]}]}


        steps = []
        for item in plan.steps:
            params = dict(item.params)
            if authorization:
                params["auth_provided"] = True
            dependencies = set(item.depends_on)
            if item.condition:
                dependencies.add(item.condition.source_step)
            steps.append(ToolStep(
                tool=item.tool,
                params=params,
                condition=StepCondition(**item.condition.model_dump()) if item.condition else None,
                depends_on=tuple(sorted(dependencies)),
                input_bindings=item.input_bindings,
                report_minimum_stock=item.report_minimum_stock,
            ))
        preflight_results = agent.execute_steps(
            steps, copy.deepcopy(world), copy.deepcopy(context), dry_run=True
        )
        preflight_failure = next((item for item in preflight_results
                                  if item.get("status") in {
                                      "blocked", "error", "auth_required", "clarification_required",
                                  }), None)
        if preflight_failure is not None:
            failure_message = (preflight_failure.get("user_message")
                               or (preflight_failure.get("trace") or ["Άγνωστο σφάλμα προελέγχου."])[0])
            message = (
                "Το σχέδιο απέτυχε στον ασφαλή προέλεγχο και δεν εκτελέστηκε. "
                f"{failure_message}"
            )
            return {
                **metadata,
                "validation_error": message,
                "preflight_status": "failed",
                "preflight_trace": preflight_results,
                "steps": plan.model_dump(mode="json")["steps"],
                "results": [{
                    "status": "blocked",
                    "tool": preflight_failure.get("tool"),
                    "user_message": message,
                    "trace": [message],
                }],
            }
        results = agent.execute_steps(steps, world, context)
        return {**metadata, "validation_error": None, "steps": plan.model_dump(mode="json")["steps"],
                "preflight_status": "passed", "preflight_trace": preflight_results,
                "results": results}
