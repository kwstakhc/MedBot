"""Read-only semantic parsing. No planner/world mutation occurs here."""
import json
import os
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field
from src.gemini import DEFAULT_MODEL, create_client, generate_with_fallback
from src.anonymize_log import redact_patient_info

INTENTS = ('FETCH','PLACE','OPEN','CLOSE','INSPECT','GIVE','CHECK_STOCK','LOCATE')

class Slots(BaseModel):
    model_config = ConfigDict(extra='forbid')
    noun: Optional[str] = None
    size: Optional[str] = None
    state: Optional[str] = None
    location: Optional[str] = None
    fallback_noun: Optional[str] = None
    pronoun: Optional[bool] = None
    excluded_state: Optional[str] = None
    excluded_size: Optional[str] = None

class Command(BaseModel):
    model_config = ConfigDict(extra='forbid')
    intent: Optional[str] = None
    slots: Slots = Field(default_factory=Slots)
    confidence: float = Field(default=0.0, ge=0, le=1)

SYSTEM_PROMPT = '''You are a Greek/English hospital inventory semantic parser, NOT a clinician.
Εξάγετε μόνο JSON σύμφωνα με το schema. Μην εκτελείτε ενέργειες, μην προτείνετε δοσολογίες.
Allowed intents: FETCH PLACE OPEN CLOSE INSPECT GIVE CHECK_STOCK LOCATE, or null.
Slots must be canonical Greek object names (Γάζα, Σύριγγα, Παρακεταμόλη, Ιβουπροφένη, Αντιβιοτικό, Μορφίνη, Επίδεσμος, Βελόνα, Οξύμετρο, Σφυγμόμετρο, Θερμόμετρο, Κουτί).
If uncertain use null and low confidence. Never invent patient details.
Examples:
"Μας τελείωσαν οι γάζες;" -> {"intent":"CHECK_STOCK","slots":{"noun":"Γάζα"},"confidence":0.9}
"Φέρε εκείνο το μικρό, όχι το μεγάλο" -> {"intent":"FETCH","slots":{"pronoun":true,"size":"μικρό","excluded_size":"μεγάλο"},"confidence":0.8}
"Μήπως υπάρχει παρακεταμόλη στη ΜΕΘ;" -> {"intent":"CHECK_STOCK","slots":{"noun":"Παρακεταμόλη","location":"ΜΕΘ"},"confidence":0.9}
"Bring the sterile gauze, not the expired one" -> {"intent":"FETCH","slots":{"noun":"Γάζα","state":"αποστειρωμένο","excluded_state":"ληγμένο"},"confidence":0.9}
'''

def parse_with_llm(text: str, model: Optional[str] = None, client=None, context=None) -> dict:
    """Parse a redacted utterance and validate the structured Gemini response."""
    if client is None:
        with create_client() as gemini:
            return parse_with_llm(text, model=model, client=gemini.models, context=context)
    contents = redact_patient_info(text)
    if context is not None:
        contents = json.dumps({"request": contents, **context.model_context()}, ensure_ascii=False)
    attempts = []
    response = generate_with_fallback(
        client, attempts=attempts,
        model=model or os.getenv("MEDBOT_LLM_MODEL", DEFAULT_MODEL),
        contents=contents,
        config={
            "system_instruction": SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "response_schema": Command,
            "temperature": 0,
        },
    )
    parsed = Command.model_validate_json(response.text or "")
    if parsed.intent not in (*INTENTS, None):
        raise ValueError('Μη επιτρεπτή πρόθεση από το LLM')
    return {'intent': parsed.intent, 'slots': parsed.slots.model_dump(), 'confidence': parsed.confidence,
            'model': attempts[-1]['responded'], 'attempts': attempts}
