"""Experiment A. Compare semantic slot values, not token positions or tool outcomes."""
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unicodedata import normalize

from src.evaluate_agent import SINGLE, ROOT
from src.single_llm_agent import SingleLLMAgent
from src.agent import HospitalAgent
from src.context import DialogueContext
from src.unified_resolver import UnifiedResolver
from src.world import setup_initial_world

FIELDS = {"TYPE": "noun", "SIZE": "size", "STATE": "state", "ZONE": "location"}
FORMS = {
    "noun": {"γάζες":"γάζα", "σύριγγες":"σύριγγα", "βελόνες":"βελόνα",
             "επίδεσμο":"επίδεσμος", "οξύμετρα":"οξύμετρο", "σφυγμόμετρα":"σφυγμόμετρο"},
    "size": {"μικρή":"μικρό", "μεγάλη":"μεγάλο", "μεσαία":"μεσαίο"},
    "state": {"αποστειρωμένη":"αποστειρωμένο", "ληγμένη":"ληγμένο", "ανοιχτή":"ανοιχτό"},
    "location": {"θάλαμο":"θάλαμος"},
}


def load_nlu(split):
    if split not in ("train", "val", "test"):
        raise ValueError("Unknown split")
    return json.loads((ROOT / "data" / f"{split}.json").read_text(encoding="utf8"))


def entities(record):
    spans = []
    previous = None
    for word, tag in zip(record["tokens"], record["tags"], strict=True):
        if tag == "O":
            previous = None
            continue
        prefix, _, kind = tag.partition("-")
        if kind not in FIELDS:
            raise ValueError(tag)
        if prefix == "B":
            spans.append((FIELDS[kind], word))
        elif prefix == "I" and previous == kind:
            spans[-1] = (FIELDS[kind], spans[-1][1] + " " + word)
        else:
            raise ValueError(tag)
        previous = kind
    return spans


def canonical(field, value):
    word = normalize("NFC", " ".join(str(value).lower().split()))
    return FORMS[field].get(word, word)


def score(record, predictions):
    gold = Counter((k, canonical(k, v)) for k, v in entities(record))
    actual = Counter((k, canonical(k, v)) for pred in predictions
                     for k, v in pred["slots"].items() if k in FORMS and v is not None)
    intents = [p.get("intent") for p in predictions]
    return dict(intent_correct=intents == [record["intent"]], tp=(gold & actual).total(),
                fp=(actual - gold).total(), fn=(gold - actual).total(),
                missing=list((gold - actual).elements()), extra=list((actual - gold).elements()))


def evaluate_nlu(split="val", mode="Rule-based", *, llm=None, output=None, live=False):
    if mode not in ("Rule-based", SINGLE):
        raise ValueError(mode)
    if mode == SINGLE and llm is None:
        if not live:
            raise ValueError("Live Gemini requires live=True")
        llm = SingleLLMAgent()
    records = load_nlu(split)
    rows = []
    for index, record in enumerate(records):
        text = " ".join(record["tokens"])
        world, ctx = setup_initial_world(), DialogueContext()
        attempts, error, model = [], None, None
        if mode == SINGLE:
            try:
                plan, meta = llm.propose(text, world, ctx, HospitalAgent(), attempts=attempts)
                predictions = [p.model_dump() for p in plan.interpretations]
                model = meta["model"]
            except Exception as exc:
                error, predictions = type(exc).__name__, []
        else:
            parsed = UnifiedResolver(world).resolve_command(text, ctx, nlu_mode=mode)
            predictions = [dict(intent=p.get("intent"), slots=(p.get("parsed_command") or {}).get("slots") or {})
                           for p in parsed]
        rows.append(dict(index=index, text=text, intent=record["intent"], entities=entities(record),
                         predictions=predictions, attempts=attempts, error=error, model=model,
                         **score(record, predictions)))
    tp, fp, fn = [sum(r[key] for r in rows) for key in ("tp", "fp", "fn")]
    summary = dict(n=len(rows), intent_accuracy=sum(r["intent_correct"] for r in rows)/len(rows),
                   slot_precision=tp/(tp+fp) if tp+fp else None, slot_recall=tp/(tp+fn) if tp+fn else None,
                   slot_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                   tp=tp, fp=fp, fn=fn, errors=sum(bool(r["error"]) for r in rows),
                   missing_predictions=sum(not r["predictions"] for r in rows),
                   models=sorted({r["model"] for r in rows if r["model"]}),
                   fallback_rows=sum(len(r["attempts"])>1 for r in rows))
    report = dict(split=split, mode=mode, summary=summary, rows=rows,
                  configured_model=getattr(llm, "model", None))
    if output is not None:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") +
                         "_" + split + "_" + mode.replace(" ", "_") + ".json")
        report["file"] = str(path)
        with path.open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    return report

