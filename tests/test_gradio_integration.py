from types import SimpleNamespace
import importlib
import copy
import json


def test_gradio_command_path_runs_greek_nlu_to_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDBOT_DB_PATH", str(tmp_path / "ui-test.sqlite3"))
    app = importlib.import_module("gradio_app")

    _textbox, history, trace, inventory, _audit = app.process_command(
        "Πόσες σύριγγες 5ml έχουμε;", [], "nurse", "Φαρμακείο", False, "Rule-based"
    )

    assert history[-1]["content"].startswith("✅")
    assert "σύριγγα" in history[-1]["content"].casefold()
    assert "inventory.check_stock" in trace
    assert not inventory.empty

    before_quantity = app.world.objects["siringa_5ml"].total_quantity
    before_context = copy.deepcopy(app.context)
    _textbox, history, trace, _inventory, _audit = app.process_command(
        "Φέρε μου δύο σύριγγες 5ml.", history, "nurse", "Φαρμακείο", False, "Rule-based"
    )
    assert "inventory.fetch" in trace
    assert app.world.objects["siringa_5ml"].total_quantity == before_quantity - 2

    history, _message, _inventory = app.undo_last(history)
    assert app.world.objects["siringa_5ml"].total_quantity == before_quantity
    assert app.context.last_mentioned_objects == before_context.last_mentioned_objects


def test_gradio_single_llm_mode_uses_its_own_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDBOT_DB_PATH", str(tmp_path / "single-llm-ui.sqlite3"))
    app = importlib.import_module("gradio_app")

    class FakeGemini:
        def generate_content(self, **kwargs):
            return SimpleNamespace(text=json.dumps({
                "steps": [{"tool": "inventory.locate", "params": {"object_id": "oxy"}}]
            }), usage_metadata=None)

    from src.single_llm_agent import SingleLLMAgent
    monkeypatch.setattr(app, "single_llm_agent", SingleLLMAgent(client=FakeGemini()))
    _textbox, history, trace, _inventory, _audit = app.process_command(
        "Πού βρίσκεται το οξύμετρο;", [], "nurse", "Φαρμακείο", False
    )

    assert "Single LLM Agent" in trace
    assert "inventory.locate" in trace
    assert history[-1]["content"].startswith("✅")
