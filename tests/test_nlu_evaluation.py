import json
from types import SimpleNamespace
import pytest
from src.evaluate_nlu import entities, score, evaluate_nlu, SINGLE, SingleLLMAgent, HospitalAgent


def test_semantic_slots():
    r = dict(tokens=["σύριγγες","μικρή"], tags=["B-TYPE","B-SIZE"], intent="FETCH")
    s = score(r, [dict(intent="PLACE", slots=dict(noun="Σύριγγα",size="μεγάλο"))])
    assert not s["intent_correct"] and (s["tp"],s["fp"],s["fn"]) == (1,1,1)
    assert score(r, [])["fn"] == 2
    assert score(r, [dict(intent="FETCH",slots=dict(size="μικρό"))])["tp"] == 1
    with pytest.raises(ValueError):
        entities(dict(tokens=["x"],tags=["I-TYPE"]))


def test_guard():
    with pytest.raises(ValueError,match="live"):
        evaluate_nlu("test", SINGLE)


def test_offline_paths(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("No execution in NLU")
    monkeypatch.setattr(HospitalAgent, "execute_steps", forbidden)
    class Fake:
        calls = 0
        def generate_content(self, **kw):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(text="invalid", usage_metadata=None, model_version="fake")
            return SimpleNamespace(text='{"interpretations":[{"intent":"FETCH","slots":{}}]}',
                                   usage_metadata=None, model_version="fake")
    client = Fake()
    a = evaluate_nlu("test")
    b = evaluate_nlu("test", SINGLE, llm=SingleLLMAgent(client=client),output=tmp_path)
    assert client.calls == len(a["rows"]) == b["summary"]["n"] == 61
    assert [r["text"] for r in a["rows"]] == [r["text"] for r in b["rows"]]
    assert b["summary"]["fn"] == 134 and b["summary"]["errors"] == 1
    assert b["summary"]["missing_predictions"] == 1 and b["summary"]["models"] == ["fake"]
    assert json.loads(next(tmp_path.glob("*.json")).read_text("utf8"))["summary"] == b["summary"]

