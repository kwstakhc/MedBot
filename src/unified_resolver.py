"""Application-facing NLU facade.

The previous implementation downloaded several large Hugging Face models in
the constructor. The live application now uses the offline symbolic planner by
default; Gemini is an opt-in fallback through the Hybrid mode.
"""
from src.command_planner import plan_command
from src.context import DialogueContext
from src.world import WorldState


class UnifiedResolver:
    """Resolve natural-language commands into grounded, non-executing requests."""

    def __init__(self, world: WorldState):
        self.world = world

    def resolve_atomic(self, action_dict: dict, context: DialogueContext):
        """Compatibility wrapper for callers that previously resolved one atom."""
        text = action_dict.get("raw_utterance") or action_dict.get("object_query") or ""
        if action_dict.get("action"):
            text = f"{action_dict['action']} {text}".strip()
        return plan_command(str(text), self.world, context, nlu_mode="Rule-based")[0]

    def resolve_command(self, utterance: str, context: DialogueContext, nlu_mode: str = "Rule-based"):
        """Return an ordered list of structured actions; never mutate world state."""
        return plan_command(utterance, self.world, context, nlu_mode=nlu_mode)
