from src.agent import HospitalAgent
from src.context import DialogueContext
from src.persistence import SQLiteStore
from src.unified_resolver import UnifiedResolver
from src.world import setup_initial_world


def test_greek_conditional_stock_then_fetch():
    world = setup_initial_world()
    context = DialogueContext()
    resolver = UnifiedResolver(world)
    agent = HospitalAgent()
    command = "Έλεγξε αν υπάρχουν τουλάχιστον 10 σύριγγες των 5ml και, αν υπάρχουν, φέρε μου 3."

    planned = resolver.resolve_command(command, context)
    assert [item["intent"] for item in planned] == ["CHECK_STOCK", "FETCH"]
    assert planned[0]["object_id"] == planned[1]["object_id"] == "siringa_5ml"
    assert planned[1]["action_req"]["quantity"] == 3
    assert planned[1]["condition"] == {
        "source_step": 0, "field": "quantity", "operator": "gte", "value": 10
    }

    results = agent.execute_resolved(planned, world, context)
    assert [item["status"] for item in results] == ["success", "success"]
    assert world.objects["siringa_5ml"].total_quantity == 57
    assert world.agents["user"].holding["siringa_5ml"] == 3
    assert "Μεταφέρθηκαν 3 τεμ." in results[1]["user_message"]


def test_false_stock_condition_skips_mutation():
    world = setup_initial_world()
    context = DialogueContext()
    planned = UnifiedResolver(world).resolve_command(
        "Έλεγξε αν υπάρχουν τουλάχιστον 100 σύριγγες των 5ml και, αν υπάρχουν, φέρε μου 3.", context
    )
    results = HospitalAgent().execute_resolved(planned, world, context)
    assert [item["status"] for item in results] == ["success", "skipped"]
    assert world.objects["siringa_5ml"].total_quantity == 60
    assert not world.agents["user"].holding


def test_locate_then_check_availability_and_report_threshold():
    world = setup_initial_world()
    context = DialogueContext()
    planned = UnifiedResolver(world).resolve_command(
        "Βρες πού βρίσκεται η παρακεταμόλη, έλεγξε τη διαθεσιμότητά της και ενημέρωσέ με αν επαρκεί για 5 μονάδες.",
        context,
    )
    assert [item["intent"] for item in planned] == ["LOCATE", "CHECK_STOCK"]
    assert [item["object_id"] for item in planned] == ["paracetamol", "paracetamol"]
    results = HospitalAgent().execute_resolved(planned, world, context)
    assert [item["status"] for item in results] == ["success", "success"]
    assert results[1]["data"]["sufficient"] is True
    assert "Επάρκεια για 5 τεμ.: Ναι" in results[1]["user_message"]
    assert world.objects["paracetamol"].total_quantity == 55


def test_ambiguous_and_missing_arguments_request_clarification():
    world = setup_initial_world()
    context = DialogueContext()
    resolver = UnifiedResolver(world)

    ambiguous = resolver.resolve_command("Φέρε μου τη σύριγγα", context)
    result = HospitalAgent().execute_resolved(ambiguous, world, context)
    assert result[0]["status"] == "clarification_required"
    assert "διευκρινίστε" in result[0]["user_message"].casefold()
    assert world.objects["siringa_5ml"].total_quantity == 60

    missing = resolver.resolve_command("Φέρε μου σύριγγες 5ml", context)
    result = HospitalAgent().execute_resolved(missing, world, context)
    assert result[0]["status"] == "clarification_required"
    assert context.awaiting_clarification is True
    resumed = resolver.resolve_command("3", context)
    assert resumed[0]["action_req"]["quantity"] == 3
    result = HospitalAgent().execute_resolved(resumed, world, context)
    assert result[0]["status"] == "success"


def test_context_reference_and_no_context_clarification():
    world = setup_initial_world()
    context = DialogueContext()
    resolver = UnifiedResolver(world)
    agent = HospitalAgent()

    first = resolver.resolve_command("Φέρε μου μία σύριγγα 5ml", context)
    assert agent.execute_resolved(first, world, context)[0]["status"] == "success"
    follow_up = resolver.resolve_command("Φέρε μου άλλα δύο από εκείνα", context)
    assert follow_up[0]["object_id"] == "siringa_5ml"
    assert follow_up[0]["action_req"]["quantity"] == 2
    assert agent.execute_resolved(follow_up, world, context)[0]["status"] == "success"
    assert world.agents["user"].holding["siringa_5ml"] == 3

    empty_context = DialogueContext()
    orphan = resolver.resolve_command("Φέρε μου άλλα δύο από εκείνα", empty_context)
    assert agent.execute_resolved(orphan, world, empty_context)[0]["status"] == "clarification_required"


def test_sqlite_restart_persists_inventory_holding_and_container_state(tmp_path):
    store = SQLiteStore(tmp_path / "medbot.sqlite3")
    world = setup_initial_world()
    world.objects["first_aid_kit"].is_open = True
    world.agents["user"].holding["siringa_5ml"] = 2
    world.objects["siringa_5ml"].batches[0].quantity = 47
    store.save_world(world)

    restarted_world = setup_initial_world()
    store.load_world(restarted_world)
    assert restarted_world.objects["siringa_5ml"].total_quantity == 47
    assert restarted_world.agents["user"].holding["siringa_5ml"] == 2
    assert restarted_world.objects["first_aid_kit"].is_open is True


def test_database_commit_failure_rolls_back_world_and_context():
    class FailingStore:
        def commit_execution(self, *args, **kwargs):
            raise OSError("simulated database failure")

    world = setup_initial_world()
    context = DialogueContext()
    resolver = UnifiedResolver(world)
    before = world.objects["siringa_5ml"].total_quantity
    planned = resolver.resolve_command("Φέρε μου μία σύριγγα 5ml", context)
    result = HospitalAgent(store=FailingStore()).execute_resolved(planned, world, context)
    assert result[0]["status"] == "error"
    assert world.objects["siringa_5ml"].total_quantity == before
    assert world.agents["user"].holding == {}
    assert context.last_mentioned_objects == []
