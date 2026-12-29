from types import SimpleNamespace
from src.hybrid_parser import parse_hybrid
from src.world import setup_initial_world
from src.context import DialogueContext
from src.planner import plan_and_execute
from src.llm_parser import parse_with_llm


class FakeGemini:
    def __init__(self, content):
        self.content = content

    def generate_content(self, **kwargs):
        assert kwargs["config"]["temperature"] == 0
        assert kwargs["config"]["response_mime_type"] == "application/json"
        return SimpleNamespace(text=self.content)


def test_llm_fallback():
    result = parse_hybrid('ασαφές', llm_fn=lambda _: {'intent':'LOCATE','slots':{'noun':'Γάζα'},'confidence':0.91})
    assert result['layer_used'].startswith('Layer 4')
    assert result['parsed_command']['intent'] == 'LOCATE'


def test_symbolic_no_llm():
    def fail(_):
        raise AssertionError('LLM should not be invoked')
    assert parse_hybrid('φέρε παρακεταμόλη', llm_fn=fail)['layer_used'].startswith('Layer 1')


def test_llm_structured_output_is_schema_validated():
    parsed = parse_with_llm(
        "Πού βρίσκεται η παρακεταμόλη;",
        client=FakeGemini('{"intent":"LOCATE","slots":{"noun":"Παρακεταμόλη"},"confidence":0.9}'),
    )
    assert parsed["intent"] == "LOCATE"
    assert parsed["slots"]["noun"] == "Παρακεταμόλη"


def test_llm_rejects_invalid_structured_output():
    import pytest
    with pytest.raises(ValueError):
        parse_with_llm("κάτι", client=FakeGemini('{"intent":"DELETE_WORLD","slots":{},"confidence":0.99}'))


def test_hybrid_falls_back_when_gemini_client_fails():
    def unavailable(_):
        raise RuntimeError("service unavailable")
    result = parse_hybrid("κάτι ασαφές", llm_fn=unavailable)
    assert result["fallback_error"] == "RuntimeError"
    assert result["layer_used"].startswith("Layer 1")


def test_interaction_blocks_without_mutation():
    world = setup_initial_world()
    agent = world.agents['user']
    agent.holding['ibuprofen'] = 2
    before = agent.holding['ibuprofen']
    res = plan_and_execute({'action':'GIVE','object_id':'ibuprofen','quantity':1,
        'concomitant_medications':['paracetamol']}, world, DialogueContext())
    assert res['status'] == 'blocked'
    assert agent.holding['ibuprofen'] == before


def test_rbac_blocks_controlled_fetch_even_with_override():
    world = setup_initial_world()
    before = world.objects['morphine'].total_quantity
    res = plan_and_execute({'action':'FETCH','object_id':'morphine','quantity':1,'auth_provided':True}, world, DialogueContext())
    assert res['status'] == 'blocked'
    assert world.objects['morphine'].total_quantity == before
