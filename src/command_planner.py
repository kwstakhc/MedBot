"""Deterministic Greek command planning for the MedBot hospital microworld.

This module turns one utterance into ordered, grounded action requests. It does
not execute tools or mutate the world. Tool choice and all state changes remain
the responsibility of the registry and guarded executor.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Optional

from rapidfuzz import fuzz

from src.context import DialogueContext
from src.lexicon import extract_quantity_and_assumptions
from src.parser import parse_command
from src.world import WorldState


ACTION_MARKER = re.compile(
    r"\b(?:δώσε\s+μου|φέρε|φέρτε|πάρε|παρέδωσε|χορήγησε|"
    r"βάλε|τοποθέτησε|άφησε|άνοιξε|ξεκλείδωσε|κλείσε|σφράγισε|"
    r"έλεγξε|τσέκαρε|εξέτασε|δες|βρες|εντόπισε|"
    r"bring|fetch|get|give|place|put|open|unlock|close|inspect|check|find|locate)\b",
    re.IGNORECASE,
)
OUT_OF_SCOPE = re.compile(
    r"\b(?:weather|time|joke|sports|news|music|καιρ\w*|ωρ\w*|αστεί\w*|μουσικ\w*)\b",
    re.IGNORECASE,
)
PRONOUN = re.compile(
    r"\b(?:εκείνο|εκείνα|εκείνη|εκείνου|αυτό|αυτά|αυτή|το|τη|την|τον|της|τους|"
    r"it|that|those|them)\b",
    re.IGNORECASE,
)
MINIMUM_STOCK = re.compile(r"\b(?:τουλάχιστον|τουλαχιστον|at\s+least)\s+(\d+)\b", re.IGNORECASE)
REPORT_THRESHOLD = re.compile(r"\b(?:επαρκεί\s+για|αρκετό\s+για|enough\s+for)\s+(\d+)\b", re.IGNORECASE)
CONDITIONAL = re.compile(r"\b(?:αν|εφόσον|σε\s+περίπτωση\s+που|if|provided\s+that)\b", re.IGNORECASE)
FALLBACK_EN = re.compile(
    r"^\s*if\s+(?P<primary>.+?)\s+(?:is\s+)?out\s+of\s+stock\s*[,;]?\s*"
    r"(?:bring|fetch|get)\s+(?P<alternate>.+?)(?:\s+instead)?[.!?]*\s*$",
    re.IGNORECASE,
)
FALLBACK_EL = re.compile(
    r"^\s*αν\s+(?:δεν\s+έχει|δεν\s+υπάρχει)\s+(?P<primary>.+?)\s*[,;]?\s*"
    r"(?:φέρε|φέρτε|πάρε)\s+(?P<alternate>.+?)(?:\s+αντ['’]?\s+αυτού)?[.!?]*\s*$",
    re.IGNORECASE,
)


@dataclass
class ActionClause:
    text: str
    start: int
    end: int
    preceding_text: str = ""


def _fold(value: str) -> str:
    normalized = unicodedata.normalize("NFD", value.casefold())
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def _split_action_clauses(utterance: str) -> list[ActionClause]:
    matches = list(ACTION_MARKER.finditer(utterance))
    if not matches:
        return [ActionClause(utterance.strip(), 0, len(utterance))]

    clauses: list[ActionClause] = []
    for index, match in enumerate(matches):
        start = 0 if index == 0 else match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(utterance)
        if index == 0:
            text = utterance[start:end].strip()
            preceding = ""
        else:
            text = utterance[start:end].strip()
            previous_end = matches[index - 1].end()
            preceding = utterance[previous_end:match.start()]
        if text:
            clauses.append(ActionClause(text, start, end, preceding))
    return clauses or [ActionClause(utterance.strip(), 0, len(utterance))]


def _parse_clause(text: str, nlu_mode: str, context) -> tuple[dict[str, Any], str, float, Optional[str]]:
    parsed = parse_command(text)
    layer = "Layer 1 (Symbolic Rules)"
    score = 1.0 if parsed.get("intent") else 0.0
    fallback_error = None
    if nlu_mode.casefold().startswith("hybrid"):
        # parse_hybrid calls the Gemini model only when the symbolic
        # result is too weak. Its output is still validated before use.
        from src.hybrid_parser import parse_hybrid

        routed = parse_hybrid(text, context=context)
        if routed["layer_used"].startswith("Layer 4"):
            parsed = routed["parsed_command"]
            layer = routed["layer_used"]
            score = float(routed["confidence"])
        else:
            layer = routed["layer_used"]
            score = float(routed["confidence"])
        fallback_error = routed.get("fallback_error")
    return parsed, layer, score, fallback_error


def _matches_size(obj_size: Optional[str], requested: Optional[str]) -> bool:
    if not requested:
        return True
    if not obj_size:
        return False
    requested_folded = _fold(requested)
    obj_folded = _fold(obj_size)
    aliases = {
        "μικρό": {"5x5", "1ml", "21g"},
        "μεσαίο": {"5ml"},
        "μεγάλο": {"10x10", "10ml", "18g"},
    }
    return obj_folded == requested_folded or obj_size.casefold() in aliases.get(requested, set())


def _resolve_object(
    clause: str,
    parsed: dict[str, Any],
    world: WorldState,
    context: DialogueContext,
    inherited_object: Optional[str],
    use_location_filter: bool = True,
) -> tuple[Optional[str], Optional[str]]:
    slots = parsed.get("slots") or {}
    noun = slots.get("noun")
    size = slots.get("size")
    location = slots.get("location")
    state = slots.get("state")
    has_pronoun = bool(slots.get("pronoun") or PRONOUN.search(clause))

    # An explicit noun or property always takes precedence over inherited state.
    candidates = list(world.objects.values())
    if noun:
        candidates = [obj for obj in candidates if _fold(obj.name) == _fold(noun)]
    else:
        query = _fold(clause)
        scored: list[tuple[int, Any]] = []
        for obj in candidates:
            names = [obj.name, *obj.aliases]
            best = 0
            for alias in names:
                alias_folded = _fold(alias)
                if not alias_folded:
                    continue
                if re.search(r"(?<!\w)" + re.escape(alias_folded) + r"(?!\w)", query):
                    best = 100
                    break
                best = max(best, fuzz.partial_ratio(alias_folded, query))
            if best >= 88:
                scored.append((best, obj))
        if scored:
            best_score = max(score for score, _ in scored)
            best_objects = [obj for score, obj in scored if score == best_score]
            # Similar aliases for variants of the same catalog item remain
            # ambiguous unless size, location, or dialogue context resolves it.
            candidates = best_objects
        elif has_pronoun and context.last_mentioned_objects:
            object_id = context.last_mentioned_objects[0]
            return (object_id, None) if object_id in world.objects else (None, "Δεν ξέρω σε ποιο αντικείμενο αναφέρεστε.")
        elif inherited_object:
            return (inherited_object, None)
        else:
            return None, "Δεν αναγνωρίστηκε αντικείμενο αποθήκης. Παρακαλώ διευκρινίστε ποιο αντικείμενο εννοείτε."

    if size:
        candidates = [obj for obj in candidates if _matches_size(obj.size, size)]
    if location and use_location_filter:
        candidates = [obj for obj in candidates if any(b.zone == location and b.quantity > 0 for b in obj.batches)]
    if state == "αποστειρωμένο":
        candidates = [obj for obj in candidates if "sterile" in obj.id]
    elif state == "ανοιχτό":
        candidates = [obj for obj in candidates if obj.is_open]
    if slots.get("excluded_size"):
        excluded = slots["excluded_size"]
        candidates = [obj for obj in candidates if not obj.size or not _matches_size(obj.size, excluded)]
    if slots.get("excluded_state") == "αποστειρωμένο":
        candidates = [obj for obj in candidates if "sterile" not in obj.id]

    if has_pronoun and context.last_mentioned_objects:
        recent = context.last_mentioned_objects[0]
        if any(obj.id == recent for obj in candidates):
            return recent, None

    if len(candidates) == 1:
        return candidates[0].id, None
    if not candidates:
        return None, "Δεν βρέθηκε αντικείμενο αποθήκης με αυτά τα χαρακτηριστικά."

    options = []
    for obj in candidates:
        zones = sorted({batch.zone for batch in obj.batches if batch.quantity > 0})
        qualifier = f", {obj.size}" if obj.size else ""
        where = f" ({', '.join(zones)})" if zones else ""
        options.append(f"{obj.name}{qualifier}{where}")
    return None, "Υπάρχουν περισσότερα από ένα πιθανά αντικείμενα: " + "; ".join(options) + ". Παρακαλώ διευκρινίστε."


def _plan_if_out_of_stock(utterance: str, world: WorldState, context: DialogueContext):
    match = FALLBACK_EN.match(utterance) or FALLBACK_EL.match(utterance)
    if not match:
        return None
    primary_query = match.group("primary").strip()
    alternate_query = match.group("alternate").strip()
    primary_id, primary_error = _resolve_object(
        primary_query, parse_command(primary_query), world, context, None, use_location_filter=False
    )
    alternate_parsed = parse_command(alternate_query)
    alternate_id, alternate_error = _resolve_object(
        alternate_query, alternate_parsed, world, context, None, use_location_filter=False
    )
    if primary_error or alternate_error:
        error = primary_error or alternate_error
        return [{"intent": None, "object_id": None, "layer": "Layer 4 (Clarification)",
                 "confidence": 0.0, "error": error, "action_req": {},
                 "raw_atomic": {"text": utterance}}]
    quantity, assumption = extract_quantity_and_assumptions(alternate_query)
    if quantity is None or not float(quantity).is_integer() or quantity < 1:
        return [{"intent": None, "object_id": None, "layer": "Layer 4 (Clarification)",
                 "confidence": 0.0, "error": "Δώστε θετική ακέραια ποσότητα για το εναλλακτικό αντικείμενο.",
                 "action_req": {}, "raw_atomic": {"text": utterance}}]
    first = {"intent": "CHECK_STOCK", "object_id": primary_id,
             "layer": "Layer 1 (Symbolic Rules)", "confidence": 1.0, "error": None,
             "action_req": {"action": "CHECK_STOCK", "object_id": primary_id},
             "parsed_command": parse_command(primary_query), "raw_atomic": {"action": "CHECK_STOCK", "object_query": primary_query},
             "condition": None}
    fetch_req = {"action": "FETCH", "object_id": alternate_id, "quantity": int(quantity)}
    if assumption:
        fetch_req["assumed_quantity_msg"] = assumption
    second = {"intent": "FETCH", "object_id": alternate_id,
              "layer": "Layer 1 (Symbolic Rules)", "confidence": 1.0, "error": None,
              "action_req": fetch_req,
              "parsed_command": {"intent": "FETCH", "slots": alternate_parsed.get("slots", {})},
              "raw_atomic": {"action": "FETCH", "object_query": alternate_query},
              "condition": {"source_step": 0, "field": "quantity", "operator": "eq", "value": 0},
              "depends_on": [0]}
    return [first, second]


def plan_command(
    utterance: str,
    world: WorldState,
    context: DialogueContext,
    nlu_mode: str = "Rule-based",
) -> list[dict[str, Any]]:
    """Return validated-shape NLU requests without performing state changes."""
    text = utterance.strip()
    if not text:
        return [{"intent": None, "object_id": None, "layer": "Layer 4 (Clarification)",
                 "confidence": 0.0, "error": "Παρακαλώ πληκτρολογήστε μια εντολή.", "action_req": {}}]
    if OUT_OF_SCOPE.search(text):
        return [{"intent": None, "object_id": None, "layer": "Layer 4 (OOD)",
                 "confidence": 0.0, "error": "Η MedBot διαχειρίζεται μόνο αποθέματα του νοσοκομειακού μικρόκοσμου.", "action_req": {}}]

    fallback_plan = _plan_if_out_of_stock(text, world, context)
    if fallback_plan is not None:
        return fallback_plan

    # Resume a pending quantity clarification from the previous turn.
    if context.awaiting_clarification and context.clarification_object:
        quantity, _ = extract_quantity_and_assumptions(text)
        parsed_reply = parse_command(text)
        if quantity is not None and not parsed_reply.get("intent"):
            intent = context.clarification_intent or "FETCH"
            object_id = context.clarification_object
            context.awaiting_clarification = False
            context.clarification_intent = None
            context.clarification_object = None
            req = {"action": intent, "object_id": object_id, "quantity": int(quantity)}
            return [{"intent": intent, "object_id": object_id, "layer": "Layer 1 (Context Recency)",
                     "confidence": 1.0, "error": None, "action_req": req,
                     "parsed_command": {"intent": intent, "slots": {"noun": world.objects[object_id].name}},
                     "raw_atomic": {"action": intent, "object_query": text}, "condition": None}]

    clauses = _split_action_clauses(text)
    results: list[dict[str, Any]] = []
    previous_object: Optional[str] = None
    previous_intent: Optional[str] = None
    previous_minimum: Optional[int] = None

    for index, clause in enumerate(clauses):
        parsed, layer, score, fallback_error = _parse_clause(clause.text, nlu_mode, context)
        intent = parsed.get("intent")
        slots = parsed.get("slots") or {}
        if not intent and (slots.get("noun") or PRONOUN.search(clause.text)
                           or re.search(r"\b(?:actually|make\s+it|κάν'\s*το|κάνε\s+το)\b", clause.text, re.IGNORECASE)):
            intent = "FETCH"
        if not intent:
            results.append({"intent": None, "object_id": None, "layer": "Layer 4 (Clarification)",
                            "confidence": score, "error": "Δεν αναγνωρίστηκε η ενέργεια. Παρακαλώ διευκρινίστε τι θέλετε να γίνει.",
                            "action_req": {}, "parsed_command": parsed, "raw_atomic": {"text": clause.text},
                            "llm_fallback_error": fallback_error})
            previous_intent = None
            continue

        object_id: Optional[str] = None
        object_ids: list[str] = []
        error: Optional[str] = None
        object_id, error = _resolve_object(clause.text, parsed, world, context, previous_object,
                                           use_location_filter=intent != "CHECK_STOCK")
        # Aggregate safe inventory questions over same-name variants (for
        # example, total gauze stock) while keeping mutating requests
        # clarification-gated when a size is not specified.
        if error and intent == "CHECK_STOCK" and slots.get("noun") and not slots.get("size"):
            object_ids = [obj.id for obj in world.objects.values()
                          if _fold(obj.name) == _fold(slots["noun"])]
            if len(object_ids) > 1:
                error = None
                object_id = None
        uses_previous = bool(index > 0 and previous_intent and object_id and object_id == previous_object)
        if error:
            layer = "Layer 4 (Clarification)"

        action_req: dict[str, Any] = {"action": intent}
        if object_id:
            action_req["object_id"] = object_id
        if object_ids:
            action_req["object_ids"] = object_ids
        if slots.get("location"):
            action_req["location"] = slots["location"]
        if slots.get("excluded_size"):
            action_req["excluded_size"] = slots["excluded_size"]
        if slots.get("excluded_state"):
            action_req["excluded_state"] = slots["excluded_state"]

        if intent in ("FETCH", "GIVE", "PLACE") and not error:
            quantity, assumption = extract_quantity_and_assumptions(clause.text)
            if quantity is None:
                if object_id:
                    context.awaiting_clarification = True
                    context.clarification_intent = intent
                    context.clarification_object = object_id
                error = "Πόσα τεμάχια χρειάζεστε;"
            elif not float(quantity).is_integer() or quantity < 0:
                error = "Η ποσότητα πρέπει να είναι θετικός ακέραιος. Παρακαλώ δώστε νέα ποσότητα."
            else:
                action_req["quantity"] = int(quantity)
                if assumption:
                    action_req["assumed_quantity_msg"] = assumption
            if error:
                layer = "Layer 4 (Clarification)"
            if error:
                layer = "Layer 4 (Clarification)"

        condition = None
        if index > 0 and previous_intent == "CHECK_STOCK" and CONDITIONAL.search(clause.preceding_text):
            condition = {"source_step": index - 1, "field": "quantity", "operator": "gte",
                         "value": previous_minimum if previous_minimum is not None else 1}

        input_bindings = {}
        if uses_previous:
            input_bindings["object_id"] = {"source_step": index - 1, "field": "object_id"}

        minimum_match = MINIMUM_STOCK.search(clause.text)
        current_minimum = int(minimum_match.group(1)) if minimum_match else None
        report_match = REPORT_THRESHOLD.search(text)
        report_minimum = int(report_match.group(1)) if report_match and intent == "CHECK_STOCK" else None

        res = {
            "intent": intent,
            "object_id": object_id,
            "layer": layer,
            "confidence": score,
            "error": error,
            "action_req": action_req,
            "parsed_command": parsed,
            "raw_atomic": {"action": intent, "object_query": clause.text},
            "raw_utterance": text,
            "condition": condition,
            "input_bindings": input_bindings,
            "depends_on": [index - 1] if input_bindings else [],
            "report_minimum_stock": report_minimum,
            "llm_fallback_error": fallback_error,
        }
        results.append(res)
        if object_id:
            previous_object = object_id
        elif object_ids:
            previous_object = None
        previous_intent = intent
        previous_minimum = current_minimum

    return results
