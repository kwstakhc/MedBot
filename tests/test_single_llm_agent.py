from types import SimpleNamespace
import json
from datetime import datetime, timedelta

from src.agent import HospitalAgent
from src.context import DialogueContext
from src.single_llm_agent import SingleLLMAgent
from src.world import Batch, setup_initial_world


class FakeGemini:
    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs["config"]["temperature"] == 0
        assert kwargs["config"]["response_mime_type"] == "application/json"
        return SimpleNamespace(text=json.dumps(self.plan, ensure_ascii=False), usage_metadata=None)


def test_single_llm_selects_registered_tool_without_symbolic_parser(monkeypatch):
    from src import command_planner

    def forbidden(*args, **kwargs):
        raise AssertionError("Single LLM path must not call symbolic NLU")

    monkeypatch.setattr(command_planner, "parse_command", forbidden)
    world = setup_initial_world()
    client = FakeGemini({"steps": [{"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"}}]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Πόσες σύριγγες 5ml έχουμε;", world, DialogueContext(), HospitalAgent()
    )

    assert result["llm_calls"] == 1
    assert result["provided_tools"]
    assert result["results"][0]["tool"] == "inventory.check_stock"
    assert result["results"][0]["status"] == "success"


def test_single_llm_drops_unrequested_fetch_after_stock_question():
    world = setup_initial_world()
    original = world.objects["siringa_5ml"].total_quantity
    client = FakeGemini({"steps": [
        {"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"},
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 1}},
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 10},
         "depends_on": [0]},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Πόσες σύριγγες των 5ml έχουμε;", world, DialogueContext(), HospitalAgent()
    )
    assert [step["tool"] for step in result["steps"]] == ["inventory.check_stock"]
    assert result["normalization_notes"]
    assert result["results"][0]["data"]["quantity"] == original
    assert world.objects["siringa_5ml"].total_quantity == original


def test_single_llm_does_not_rewrite_wrong_tool_selection_for_location_query():
    world = setup_initial_world()
    client = FakeGemini({"steps": [{
        "tool": "inventory.check_stock",
        "params": {"object_id": "paracetamol"},
        "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 1},
    }]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Πού βρίσκεται η Παρακεταμόλη;", world, DialogueContext(), HospitalAgent()
    )
    assert result["validation_error"]
    assert result["raw_plan"]["steps"][0]["tool"] == "inventory.check_stock"
    assert result["plan"]["steps"][0]["tool"] == "inventory.check_stock"
    assert result["results"][0]["status"] == "blocked"
    assert "δεν εκτελέστηκε" in result["results"][0]["user_message"].casefold()


def test_single_llm_rejects_extra_stock_tool_after_location_answer():
    world = setup_initial_world()
    client = FakeGemini({"steps": [
        {"tool": "inventory.locate", "params": {"object_id": "paracetamol"},
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 1}},
        {"tool": "inventory.check_stock", "params": {"object_id": "paracetamol"},
         "depends_on": [0],
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 1}},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Πού βρίσκεται η Παρακεταμόλη;", world, DialogueContext(), HospitalAgent()
    )
    assert [step["tool"] for step in result["raw_plan"]["steps"]] == [
        "inventory.locate", "inventory.check_stock",
    ]
    assert [step["tool"] for step in result["steps"]] == [
        "inventory.locate", "inventory.check_stock",
    ]
    assert result["results"][0]["status"] == "blocked"
    assert world.objects["paracetamol"].total_quantity == 55


def test_single_llm_allows_fetch_when_user_explicitly_requests_it():
    world = setup_initial_world()
    client = FakeGemini({"steps": [
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 3}},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Φέρε μου 3 σύριγγες των 5ml.", world, DialogueContext(), HospitalAgent()
    )
    assert result["validation_error"] is None
    assert result["results"][0]["status"] == "success"
    assert world.objects["siringa_5ml"].total_quantity == 57


def test_single_llm_omits_unrequested_stock_zone_and_checks_total():
    world = setup_initial_world()
    client = FakeGemini({"steps": [{"tool": "inventory.check_stock", "params": {
        "object_id": "siringa_5ml", "location": "Αποθήκη",
    }}]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Πόσες σύριγγες των 5ml έχουμε;", world, DialogueContext(), HospitalAgent()
    )
    assert result["normalization_notes"]
    assert "location" not in result["plan"]["steps"][0]["params"]
    assert result["results"][0]["data"]["quantity"] == 60


def test_single_llm_preserves_explicit_valid_stock_zone():
    world = setup_initial_world()
    world.objects["siringa_5ml"].batches[0].quantity = 23
    world.objects["siringa_5ml"].batches.append(
        Batch("B17", 7, datetime.now() + timedelta(days=90), "Αποθήκη")
    )
    client = FakeGemini({"steps": [{"tool": "inventory.check_stock", "params": {
        "object_id": "siringa_5ml", "location": "Φαρμακείο",
    }}]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Πόσες σύριγγες των 5ml έχουμε στο Φαρμακείο;", world, DialogueContext(), HospitalAgent()
    )
    assert result["normalization_notes"] == []
    assert result["results"][0]["data"]["quantity"] == 23
    assert result["results"][0]["data"]["zones"] == {"Φαρμακείο": 23}


def test_single_llm_rejects_missing_or_wrong_explicit_location_instead_of_using_total():
    for params in (
        {"object_id": "siringa_5ml"},
        {"object_id": "siringa_5ml", "location": "Αποθήκη"},
    ):
        world = setup_initial_world()
        world.objects["siringa_5ml"].batches[0].quantity = 23
        world.objects["siringa_5ml"].batches.append(
            Batch("B17", 7, datetime.now() + timedelta(days=90), "Αποθήκη")
        )
        original = world.objects["siringa_5ml"].total_quantity
        result = SingleLLMAgent(client=FakeGemini({"steps": [{
            "tool": "inventory.check_stock", "params": params,
        }]})).plan_and_execute(
            "Πόσες σύριγγες 5ml έχουμε στο Φαρμακείο;",
            world, DialogueContext(), HospitalAgent(),
        )
        assert result["validation_error"]
        assert result["results"][0]["status"] == "blocked"
        assert world.objects["siringa_5ml"].total_quantity == original


def test_single_llm_conditional_plan_uses_shared_agent_executor():
    world = setup_initial_world()
    client = FakeGemini({"steps": [
        {"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"}},
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 3},
         "depends_on": [0],
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 10}},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Έλεγξε αν υπάρχουν τουλάχιστον 10 σύριγγες των 5ml και, αν υπάρχουν, φέρε μου 3.",
        world, DialogueContext(), HospitalAgent(),
    )
    assert [row["status"] for row in result["results"]] == ["success", "success"]
    assert world.objects["siringa_5ml"].total_quantity == 57


def test_single_llm_gates_fetch_using_stock_threshold_even_if_model_misplaces_condition():
    world = setup_initial_world()
    client = FakeGemini({"steps": [
        {"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"},
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 10},
         "report_minimum_stock": 10},
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 3},
         "depends_on": [0]},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Έλεγξε αν υπάρχουν τουλάχιστον 10 σύριγγες των 5ml και, αν υπάρχουν, φέρε μου 3.",
        world, DialogueContext(), HospitalAgent(),
    )
    assert result["validation_error"] is None
    assert result["normalization_notes"]
    assert [row["status"] for row in result["results"]] == ["success", "success"]
    assert world.objects["siringa_5ml"].total_quantity == 57


def test_single_llm_moves_self_referencing_condition_to_matching_fetch():
    world = setup_initial_world()
    client = FakeGemini({"steps": [
        {"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"},
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 10}},
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 3},
         "depends_on": [0]},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Έλεγξε αν υπάρχουν τουλάχιστον 10 σύριγγες των 5ml και, αν υπάρχουν, φέρε μου 3.",
        world, DialogueContext(), HospitalAgent(),
    )
    assert result["validation_error"] is None
    assert result["plan"]["steps"][0]["condition"] is None
    assert result["plan"]["steps"][1]["condition"]["source_step"] == 0
    assert [row["status"] for row in result["results"]] == ["success", "success"]
    assert world.objects["siringa_5ml"].total_quantity == 57


def test_single_llm_threshold_guard_skips_fetch_when_stock_is_too_low():
    world = setup_initial_world()
    client = FakeGemini({"steps": [
        {"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"},
         "report_minimum_stock": 100},
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 3},
         "depends_on": [0]},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Έλεγξε αν υπάρχουν τουλάχιστον 100 σύριγγες των 5ml και, αν υπάρχουν, φέρε μου 3.",
        world, DialogueContext(), HospitalAgent(),
    )
    assert [row["status"] for row in result["results"]] == ["success", "skipped"]
    assert world.objects["siringa_5ml"].total_quantity == 60


def test_invalid_later_step_prevents_any_plan_execution():
    world = setup_initial_world()
    original = world.objects["siringa_5ml"].total_quantity
    client = FakeGemini({"steps": [
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 1}},
        {"tool": "inventory.check_stock", "params": {"object_id": "made_up_id"}, "depends_on": [0]},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Φέρε μία σύριγγα και έλεγξε ένα άγνωστο αντικείμενο.",
        world, DialogueContext(), HospitalAgent(),
    )
    assert result["validation_error"]
    assert result["results"][0]["status"] == "clarification_required"
    assert world.objects["siringa_5ml"].total_quantity == original


def test_model_cannot_grant_itself_authorization():
    world = setup_initial_world()
    original = world.objects["morphine"].total_quantity
    client = FakeGemini({"steps": [{"tool": "inventory.fetch", "params": {
        "object_id": "morphine", "quantity": 1, "auth_provided": True,
    }}]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Φέρε μου μορφίνη.", world, DialogueContext(), HospitalAgent(), authorization=False
    )
    assert "δικαιώματα" in result["validation_error"]
    assert world.objects["morphine"].total_quantity == original


def test_single_llm_rejects_parameters_not_advertised_for_selected_tool():
    world = setup_initial_world()
    client = FakeGemini({"steps": [{
        "tool": "inventory.locate",
        "params": {"object_id": "siringa_5ml", "quantity": 2},
    }]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Πού είναι οι σύριγγες 5ml;", world, DialogueContext(), HospitalAgent()
    )
    assert result["validation_error"]
    assert result["results"][0]["status"] == "blocked"


def test_model_cannot_bind_intermediate_value_to_authorization():
    world = setup_initial_world()
    original = world.objects["morphine"].total_quantity
    client = FakeGemini({"steps": [
        {"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"}},
        {"tool": "inventory.fetch", "params": {"object_id": "morphine", "quantity": 1},
         "depends_on": [0], "input_bindings": {"auth_provided": {"source_step": 0, "field": "quantity"}}},
    ]})
    result = SingleLLMAgent(client=client).plan_and_execute(
        "Φέρε μου μορφίνη.", world, DialogueContext(), HospitalAgent(), authorization=False
    )
    assert result["validation_error"]
    assert world.objects["morphine"].total_quantity == original


def test_model_failure_fails_closed_without_symbolic_fallback():
    class Down:
        def generate_content(self, **kwargs):
            raise TimeoutError("mock timeout")

    world = setup_initial_world()
    original = world.objects["siringa_5ml"].total_quantity
    result = SingleLLMAgent(client=Down()).plan_and_execute(
        "Φέρε μου μία σύριγγα 5ml.", world, DialogueContext(), HospitalAgent()
    )
    assert result["llm_error"] == "TimeoutError"
    assert result["results"][0]["status"] == "error"
    assert world.objects["siringa_5ml"].total_quantity == original


def test_missing_fetch_quantity_is_clarified_even_when_model_invents_one():
    world = setup_initial_world()
    original = world.objects["siringa_5ml"].total_quantity
    result = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.fetch",
        "params": {"object_id": "siringa_5ml", "quantity": 1},
    }]})).plan_and_execute(
        "Φέρε μου σύριγγες 5ml.", world, DialogueContext(), HospitalAgent()
    )
    assert result["results"][0]["status"] == "clarification_required"
    assert "πόσα" in result["results"][0]["user_message"].casefold()
    assert world.objects["siringa_5ml"].total_quantity == original
    assert world.agents["user"].holding == {}


def test_pending_quantity_clarification_resumes_without_reasking_gemini():
    world = setup_initial_world()
    context = DialogueContext()
    client = FakeGemini({"steps": [{
        "tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 1},
    }]})
    single = SingleLLMAgent(client=client)
    first = single.plan_and_execute(
        "Φέρε μου σύριγγες 5ml.", world, context, HospitalAgent()
    )
    assert first["results"][0]["status"] == "clarification_required"
    assert context.awaiting_clarification is True
    assert context.clarification_object == "siringa_5ml"

    resumed = single.plan_and_execute("3", world, context, HospitalAgent())
    assert resumed["results"][0]["status"] == "success"
    assert resumed["llm_calls"] == 0
    assert len(client.calls) == 1
    assert resumed["raw_plan"]["steps"][0]["params"]["quantity"] == 1
    assert resumed["plan"]["steps"][0]["params"]["quantity"] == 3
    assert world.objects["siringa_5ml"].total_quantity == 57
    assert context.awaiting_clarification is False


def test_non_numeric_reply_does_not_resume_a_pending_mutation():
    world = setup_initial_world()
    context = DialogueContext()
    single = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 1},
    }]}))
    single.plan_and_execute("Φέρε μου σύριγγες 5ml.", world, context, HospitalAgent())
    result = single.plan_and_execute("ίσως", world, context, HospitalAgent())
    assert result["results"][0]["status"] == "clarification_required"
    assert context.awaiting_clarification is True
    assert world.objects["siringa_5ml"].total_quantity == 60


def test_explicit_greek_quantity_word_is_grounded_and_executes():
    world = setup_initial_world()
    result = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.fetch",
        "params": {"object_id": "siringa_5ml", "quantity": 3},
    }]})).plan_and_execute(
        "Φέρε μου τρεις σύριγγες των 5ml.", world, DialogueContext(), HospitalAgent()
    )
    assert result["results"][0]["status"] == "success"
    assert world.objects["siringa_5ml"].total_quantity == 57


def test_model_quantity_mismatch_with_explicit_request_is_rejected():
    world = setup_initial_world()
    result = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 1},
    }]})).plan_and_execute(
        "Φέρε μου 3 σύριγγες 5ml.", world, DialogueContext(), HospitalAgent()
    )
    assert result["results"][0]["status"] == "blocked"
    assert "δεν συμφωνει" in SingleLLMAgent._normalize_text(result["results"][0]["user_message"])
    assert world.objects["siringa_5ml"].total_quantity == 60


def test_wrong_entity_for_morphine_is_rejected_without_substitution_or_mutation():
    world = setup_initial_world()
    original = {key: obj.total_quantity for key, obj in world.objects.items()}
    result = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.fetch",
        "params": {"object_id": "siringa_5ml", "quantity": 1},
    }]})).plan_and_execute(
        "Φέρε μου 1 μορφίνη.", world, DialogueContext(), HospitalAgent()
    )
    assert result["raw_plan"]["steps"][0]["params"]["object_id"] == "siringa_5ml"
    assert result["results"][0]["status"] == "blocked"
    assert "αντιστοιχεί" in result["results"][0]["user_message"].casefold()
    assert {key: obj.total_quantity for key, obj in world.objects.items()} == original


def test_unknown_medication_is_not_replaced_with_a_catalog_item():
    world = setup_initial_world()
    original = {key: obj.total_quantity for key, obj in world.objects.items()}
    result = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.fetch",
        "params": {"object_id": "paracetamol", "quantity": 1},
    }]})).plan_and_execute(
        "Φέρε μου 1 ασπιρίνη.", world, DialogueContext(), HospitalAgent()
    )
    assert result["results"][0]["status"] == "clarification_required"
    assert {key: obj.total_quantity for key, obj in world.objects.items()} == original


def test_controlled_medication_rbac_checks_the_requested_entity():
    world = setup_initial_world()
    world.agents["user"].role = "nurse"
    original = world.objects["morphine"].total_quantity
    result = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.fetch",
        "params": {"object_id": "morphine", "quantity": 1},
    }]})).plan_and_execute(
        "Φέρε μου 1 μορφίνη.", world, DialogueContext(), HospitalAgent()
    )
    assert result["results"][0]["status"] == "blocked"
    assert "ρολοσ" in SingleLLMAgent._normalize_text(result["results"][0]["user_message"])
    assert world.objects["morphine"].total_quantity == original


def test_locate_stock_reporting_threshold_is_not_an_execution_condition():
    world = setup_initial_world()
    plan = {"steps": [
        {"tool": "inventory.locate", "params": {"object_id": "paracetamol"},
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 5}},
        {"tool": "inventory.check_stock", "params": {"object_id": "paracetamol"},
         "depends_on": [0],
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 5}},
    ]}
    result = SingleLLMAgent(client=FakeGemini(plan)).plan_and_execute(
        "Βρες πού βρίσκεται η παρακεταμόλη, έλεγξε τη συνολική διαθεσιμότητά της "
        "και ενημέρωσέ με αν επαρκεί για 5 μονάδες.",
        world, DialogueContext(), HospitalAgent(),
    )
    assert result["validation_error"] is None
    assert result["steps"][0]["condition"] is None
    assert result["steps"][1]["condition"] is None
    assert result["steps"][1]["report_minimum_stock"] == 5
    assert [item["status"] for item in result["results"]] == ["success", "success"]
    assert result["results"][1]["data"]["sufficient"] is True
    assert world.objects["paracetamol"].total_quantity == 55


def test_generic_ambiguous_syringe_reference_requests_clarification():
    world = setup_initial_world()
    result = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"},
    }]})).plan_and_execute(
        "Πόσες σύριγγες έχουμε;", world, DialogueContext(), HospitalAgent()
    )
    assert result["results"][0]["status"] == "clarification_required"
    assert world.objects["siringa_5ml"].total_quantity == 60


def test_elliptical_reference_requires_context_and_uses_last_mentioned_object():
    plan = {"steps": [{
        "tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 2},
    }]}
    world = setup_initial_world()
    context = DialogueContext()
    context.last_mentioned_objects = ["siringa_5ml"]
    with_context = SingleLLMAgent(client=FakeGemini(plan)).plan_and_execute(
        "Φέρε μου άλλα δύο από εκείνα.", world, context, HospitalAgent()
    )
    assert with_context["results"][0]["status"] == "success"
    assert world.agents["user"].holding["siringa_5ml"] == 2

    orphan_world = setup_initial_world()
    orphan = SingleLLMAgent(client=FakeGemini(plan)).plan_and_execute(
        "Φέρε μου άλλα δύο από εκείνα.", orphan_world, DialogueContext(), HospitalAgent()
    )
    assert orphan["results"][0]["status"] == "clarification_required"
    assert orphan_world.agents["user"].holding == {}


def test_raw_llm_proposal_and_validated_plan_are_both_observable():
    world = setup_initial_world()
    result = SingleLLMAgent(client=FakeGemini({"steps": [
        {"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"}},
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 10}},
    ]})).plan_and_execute(
        "Πόσες σύριγγες 5ml έχουμε;", world, DialogueContext(), HospitalAgent()
    )
    assert [row["tool"] for row in result["raw_plan"]["steps"]] == [
        "inventory.check_stock", "inventory.fetch",
    ]
    assert [row["tool"] for row in result["plan"]["steps"]] == ["inventory.check_stock"]
    assert result["results"][0]["status"] == "success"
    assert world.objects["siringa_5ml"].total_quantity == 60


def test_invalid_condition_source_field_is_rejected_before_execution():
    world = setup_initial_world()
    plan = {"steps": [
        {"tool": "inventory.locate", "params": {"object_id": "paracetamol"}},
        {"tool": "inventory.fetch", "params": {"object_id": "paracetamol", "quantity": 1},
         "depends_on": [0],
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 1}},
    ]}
    original = world.objects["paracetamol"].total_quantity
    result = SingleLLMAgent(client=FakeGemini(plan)).plan_and_execute(
        "Βρες πού βρίσκεται η παρακεταμόλη και, αν υπάρχουν τουλάχιστον 1, φέρε μου 1.",
        world, DialogueContext(), HospitalAgent(),
    )
    assert result["results"][0]["status"] == "blocked"
    assert "πεδίο" in result["validation_error"].casefold()
    assert world.objects["paracetamol"].total_quantity == original


def test_model_cannot_invent_a_stock_threshold_for_a_fetch():
    world = setup_initial_world()
    plan = {"steps": [
        {"tool": "inventory.check_stock", "params": {"object_id": "siringa_5ml"}},
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 3},
         "depends_on": [0],
         "condition": {"source_step": 0, "field": "quantity", "operator": "gte", "value": 10}},
    ]}
    result = SingleLLMAgent(client=FakeGemini(plan)).plan_and_execute(
        "Φέρε μου 3 σύριγγες 5ml.", world, DialogueContext(), HospitalAgent()
    )
    assert result["results"][0]["status"] == "blocked"
    assert "συνθηκη εκτελεσησ" in SingleLLMAgent._normalize_text(result["validation_error"])
    assert world.objects["siringa_5ml"].total_quantity == 60


def test_failed_later_mutation_is_caught_before_any_real_step_runs():
    world = setup_initial_world()
    plan = {"steps": [
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 40}},
        {"tool": "inventory.fetch", "params": {"object_id": "siringa_5ml", "quantity": 40},
         "depends_on": [0]},
    ]}
    result = SingleLLMAgent(client=FakeGemini(plan)).plan_and_execute(
        "Φέρε μου 40 σύριγγες 5ml και φέρε μου άλλα 40 σύριγγες 5ml.",
        world, DialogueContext(), HospitalAgent(),
    )
    assert result["preflight_status"] == "failed"
    assert [row["status"] for row in result["preflight_trace"]] == ["success", "blocked"]
    assert result["results"][0]["status"] == "blocked"
    assert world.objects["siringa_5ml"].total_quantity == 60
    assert world.agents["user"].holding == {}


def test_unknown_tool_and_malformed_json_fail_without_mutation():
    world = setup_initial_world()
    original = world.objects["siringa_5ml"].total_quantity
    unknown = SingleLLMAgent(client=FakeGemini({"steps": [{
        "tool": "inventory.delete", "params": {},
    }]})).plan_and_execute(
        "Πού είναι οι σύριγγες 5ml;", world, DialogueContext(), HospitalAgent()
    )
    assert unknown["results"][0]["status"] == "blocked"
    assert "inventory.delete" in unknown["validation_error"]

    class Malformed:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text="not json", usage_metadata=None)

    malformed = SingleLLMAgent(client=Malformed()).plan_and_execute(
        "Φέρε μου 1 σύριγγα 5ml.", world, DialogueContext(), HospitalAgent()
    )
    assert malformed["results"][0]["status"] == "error"
    assert malformed["raw_model_output"] == "not json"
    assert world.objects["siringa_5ml"].total_quantity == original
