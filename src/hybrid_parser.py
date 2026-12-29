"""Opt-in, confidence-gated hybrid parsing API with deterministic schema validation."""
import os
import time
from src.parser import parse_command
from src.llm_parser import parse_with_llm

CONFIDENCE_THRESHOLD = float(os.getenv('MEDBOT_CONFIDENCE_THRESHOLD', '0.65'))

def parse_hybrid(text, threshold=None, llm_fn=None, symbolic_fn=None, context=None):
    start = time.perf_counter()
    threshold = CONFIDENCE_THRESHOLD if threshold is None else threshold
    parsed = (symbolic_fn or parse_command)(text)
    # Symbolic matches are rules, not calibrated probabilities; conservative heuristic.
    confidence = 0.95 if parsed.get('intent') and parsed.get('slots', {}).get('noun') else 0.0
    layer = 'Layer 1 (Regex)'
    fallback_error = None
    if confidence < threshold:
        try:
            candidate = llm_fn(text) if llm_fn else parse_with_llm(text, context=context)
            if candidate.get('intent') and candidate.get('confidence',0) >= threshold:
                parsed = {'intent': candidate['intent'], 'slots': candidate['slots']}
                confidence = candidate['confidence']
                layer = 'Layer 4 (Gemini)'
                if candidate.get('model'):
                    layer += ' ' + candidate['model']
        except Exception as exc:
            # Gemini client errors vary by library version; all model failures
            # must fail closed to the deterministic parse.
            fallback_error = type(exc).__name__
    return {'parsed_command':parsed, 'layer_used':layer, 'confidence':confidence,
            'fallback_error': fallback_error,
            'latency_ms':round((time.perf_counter()-start)*1000,3)}
