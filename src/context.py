from src.anonymize_log import redact_patient_info
from typing import List, Optional

class DialogueContext:
    def __init__(self):
        self.last_action: Optional[str] = None
        self.last_mentioned_objects: List[str] = []
        self.last_mentioned_zone: Optional[str] = None
        self.awaiting_clarification: bool = False
        self.clarification_intent: Optional[str] = None
        self.clarification_object: Optional[str] = None
        self.single_llm_pending_plan: Optional[dict] = None
        self.pending_question: Optional[str] = None
        self.pending_utterance: Optional[str] = None
        
    def model_context(self):
        return {
            "last_action": self.last_action,
            "last_mentioned_object_ids": list(self.last_mentioned_objects),
            "last_mentioned_zone": self.last_mentioned_zone,
            "pending_clarification": {
                "awaiting": self.awaiting_clarification,
                "intent": self.clarification_intent,
                "object_id": self.clarification_object,
                "request": redact_patient_info(self.pending_utterance or ""),
                "question": redact_patient_info(self.pending_question or ""),
            },
        }

    def update(self, action: str, objects: List[str], zone: Optional[str] = None):
        if action:
            self.last_action = action
        if objects:
            self.last_mentioned_objects = objects
        if zone:
            self.last_mentioned_zone = zone
        self.awaiting_clarification = False
        self.clarification_intent = None
        self.clarification_object = None
        self.single_llm_pending_plan = None
        self.pending_question = None
        self.pending_utterance = None
