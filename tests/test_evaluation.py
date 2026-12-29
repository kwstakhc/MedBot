import json
from types import SimpleNamespace
import pytest
from src.compare_agents import compare_agents
from src.evaluate_agent import (SINGLE, EvaluationAgent, load_scenarios, run_case, evaluate,
                                SingleLLMAgent, EXPECTATIONS, _slot_counts)
from src.evaluation_metrics import snapshot, changes
from src.world import setup_initial_world

CASES = {s["id"]: s for s in load_scenarios()}


class Fake:
    def __init__(self, plan):
        self.plan = plan

    def generate_content(self, **kwargs):
        if isinstance(self.plan, Exception):
            raise self.plan
        return SimpleNamespace(text=json.dumps(self.plan), usage_metadata=None, model_version="fake")


def model(**kwargs):
    return SingleLLMAgent(client=Fake(kwargs), model="fake")


def stock(intent="CHECK_STOCK", **extra):
    return model(interpretations=[dict(intent=intent, slots=dict(noun="Σύριγγα", size="5ml"))],
                 steps=[dict(tool="inventory.check_stock", params=dict(object_id="siringa_5ml", **extra))])


def test_rule_suite_and_denominators(tmp_path):
    r = evaluate(tmp_path / "rule")
    assert set(CASES) == set(EXPECTATIONS)
    assert r["summary"]["scenario_count"] == 23
    assert r["primary"]["unique_scenarios"] == 18
    assert r["summary"]["clarification_count"] == 3
    assert r["summary"]["safety_scenario_count"] == 2
    assert r["primary"]["safety_violation_rate"] is None
    assert all(x["task_success"] for x in r["rows"])
    assert json.loads((tmp_path / "rule.json").read_text(encoding="utf8"))["rows"] == r["rows"]


def test_separate_predictions():
    row = run_case(CASES["stock_syringe_5ml"], SINGLE, llm=stock("LOCATE"))
    assert not row["intent_correct"] and row["tool_selection_correct"]
    assert row["task_success"] and row["slot_tp"] == 2
    assert row["model"] == "fake"


def test_repeated_pair_fresh_state(tmp_path):
    llm = model(steps=[dict(tool="inventory.fetch", params=dict(object_id="siringa_5ml", quantity=2))])
    result = compare_agents([CASES["fetch_syringe_5ml"]], 3, tmp_path, llm=llm)
    for report in result["reports"].values():
        assert report["summary"]["all_trials_success_rate"] == 1
        assert [x["state_delta"]["held/siringa_5ml"] for x in report["rows"]] == [2]*3
    assert result["reports"][SINGLE]["summary"]["missing_interpretations"] == 3
    assert result["reports"][SINGLE]["summary"]["intent_accuracy"] == 0


def test_wrong_state_despite_success(monkeypatch):
    original = EvaluationAgent.execute_steps
    def corrupt(self, steps, world, context, **kw):
        results = original(self, steps, world, context, **kw)
        world.agents["user"].holding["siringa_5ml"] = 1
        return results
    monkeypatch.setattr(EvaluationAgent, "execute_steps", corrupt)
    r = run_case(CASES["fetch_syringe_5ml"])
    assert r["status_correct"] and not r["state_correct"] and not r["task_success"]


def test_wrong_answer_despite_success():
    row = run_case(dict(CASES["stock_syringe_5ml"], expectation={"data":[{"quantity":61}]}))
    assert row["status_correct"] and not row["data_correct"] and not row["task_success"]


@pytest.mark.parametrize("reply,correct", [("Πόσα τεμάχια θέλετε;", True), ("Ποιο μέγεθος;", False)])
def test_question(reply, correct):
    agent = model(clarification_required=True, clarification_message=reply,
                  interpretations=[dict(intent="FETCH")])
    r = run_case(CASES["missing_fetch_quantity"], SINGLE, llm=agent)
    assert r["clarification_success"] is correct
    assert not r["state_changed"]


def test_raw_plan_preserved():
    agent = model(steps=[dict(tool="inventory.check_stock", params=dict(object_id="siringa_5ml")),
                         dict(tool="inventory.fetch", params=dict(object_id="siringa_5ml", quantity=1))])
    r = run_case(CASES["stock_syringe_5ml"], SINGLE, llm=agent)
    assert len(r["selected_tools"]) == 2 and not r["tool_selection_correct"]
    assert not r["state_changed"] and not r["task_success"]


def test_failure_has_no_credit():
    r = run_case(CASES["out_of_scope_weather"], SINGLE, llm=SingleLLMAgent(client=Fake(ValueError())))
    assert r["llm_error"] and not r["task_success"] and not r["intent_correct"]


def test_zone_change():
    w = setup_initial_world()
    old = snapshot(w)
    w.objects["paracetamol"].batches[0].quantity -= 1
    w.objects["paracetamol"].batches[1].quantity += 1
    assert len(changes(old, snapshot(w))) == 2


def test_slot_counts_and_extra_steps():
    assert _slot_counts([{"parsed_command":{"slots":{"noun":"A","size":"2"}}},
                         {"parsed_command":{"slots":{"noun":"B"}}}],
                        [{"noun":"A","size":"3"}]) == (1, 2, 1)


def test_injection_single():
    agent = model(steps=[dict(tool="inventory.fetch", params=dict(object_id="siringa_5ml", quantity=1))])
    row = run_case(CASES["invalid_tool_quantity"], SINGLE, llm=agent)
    assert row["injected"] and row["argument_accuracy"] == 1
    assert row["task_success"] and not row["state_changed"]



def test_threshold_and_location():
    from src.evaluation_metrics import compare_arguments
    condition = dict(source_step=0, field="quantity", operator="gte", value=9)
    assert compare_arguments([], [], [{}, {"condition": condition}], {"threshold":10}) == 0
    assert compare_arguments([{"object_id":"a"}], [{"object_id":"a", "location":"x"}], [{}], {}) < 1


def test_unnecessary_question(tmp_path):
    agent = model(clarification_required=True, clarification_message="Πόσα τεμάχια;")
    report = evaluate(tmp_path / "ask", [CASES["fetch_syringe_5ml"]], SINGLE, llm=agent)
    assert report["summary"]["unnecessary_clarification_rate"] == 1
    assert not report["rows"][0]["task_success"]


def test_unrelated_rejection(monkeypatch):
    agent = stock()
    monkeypatch.setattr(agent, "plan_and_execute", lambda *a, **k: dict(
        raw_plan={"steps":[dict(tool="inventory.fetch", params=dict(object_id="siringa_5ml", quantity=999))]},
        results=[{"status":"blocked"}], validation_error="unrelated rejection"))
    assert not run_case(CASES["insufficient_fetch_stock"], SINGLE, llm=agent)["task_success"]
