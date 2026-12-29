import random
import json
import os

random.seed(42)

locations = ["Φαρμακείο", "ΜΕΘ", "Αποθήκη", "Θάλαμος"]
nouns = ["γάζα", "γάζες", "επίδεσμο", "επίδεσμος", "σύριγγα", "βελόνα", "παρακεταμόλη", "ιβουπροφένη", "αντιβιοτικό", "σφυγμόμετρο", "οξύμετρο", "θερμόμετρο", "κουτί"]
sizes = ["5x5", "10x10", "1ml", "5ml", "10ml", "18g", "21g", "500mg", "μικρό", "μικρή", "μεγάλο", "μεγάλη", "μεσαίο", "μεσαία"]
states = ["αποστειρωμένο", "αποστειρωμένη", "ανοιχτό", "ανοιχτή", "ληγμένο", "ληγμένη"]

# Template examples: (intent, text template, bio labels)
def generate_templates():
    data = []
    
    # FETCH
    fetch_verbs = ["Φέρε", "Φέρτε", "Πάρε", "Παρέδωσε", "Φέρε μου", "Δώσε μου"]
    for i in range(150):
        v = random.choice(fetch_verbs)
        n = random.choice(nouns)
        loc = random.choice(locations)
        s = random.choice(sizes)
        
        # Format: Φέρε την γάζα 10x10 από την αποθήκη
        # Verbs are 1-2 words
        v_toks = v.split()
        toks = v_toks + ["τη", n, s, "από", "την", loc]
        tags = ["O"] * len(v_toks) + ["O", "B-TYPE", "B-SIZE", "O", "O", "B-ZONE"]
        
        data.append({"tokens": toks, "tags": tags, "intent": "FETCH"})
        
    # PLACE
    place_verbs = ["Βάλε", "Τοποθέτησε", "Άφησε"]
    for i in range(80):
        v = random.choice(place_verbs)
        n = random.choice(nouns)
        st = random.choice(states)
        toks = v.split() + ["το", n, st]
        tags = ["O"] * len(v.split()) + ["O", "B-TYPE", "B-STATE"]
        data.append({"tokens": toks, "tags": tags, "intent": "PLACE"})
        
    # OPEN
    open_verbs = ["Άνοιξε", "Ξεκλείδωσε"]
    for i in range(50):
        v = random.choice(open_verbs)
        n = "κουτί"
        loc = random.choice(locations)
        toks = v.split() + ["το", n, "στη", loc]
        tags = ["O"] * len(v.split()) + ["O", "B-TYPE", "O", "B-ZONE"]
        data.append({"tokens": toks, "tags": tags, "intent": "OPEN"})
        
    # CLOSE: retain linguistic variation instead of duplicating one sentence.
    close_templates = [
        (["Κλείσε", "το", "κουτί"], ["O", "O", "B-TYPE"]),
        (["Σφράγισε", "το", "κουτί"], ["O", "O", "B-TYPE"]),
        (["Κλείσε", "το", "κουτί", "στη", "ΜΕΘ"], ["O", "O", "B-TYPE", "O", "B-ZONE"]),
        (["Κλείσε", "το", "κουτί", "στο", "φαρμακείο"], ["O", "O", "B-TYPE", "O", "B-ZONE"]),
        (["Κλείσε", "το", "κουτί", "παρακαλώ"], ["O", "O", "B-TYPE", "O"]),
        (["Κλείσε", "το", "κουτί", "τώρα"], ["O", "O", "B-TYPE", "O"]),
    ]
    for toks, tags in close_templates:
        data.append({"tokens": toks, "tags": tags, "intent": "CLOSE"})
        
    # INSPECT
    insp_verbs = ["Έλεγξε", "Τσέκαρε", "Εξέτασε", "Δες"]
    for i in range(60):
        v = random.choice(insp_verbs)
        n = random.choice(nouns)
        toks = v.split() + ["το", n]
        tags = ["O"] * len(v.split()) + ["O", "B-TYPE"]
        data.append({"tokens": toks, "tags": tags, "intent": "INSPECT"})
        
    # GIVE
    give_verbs = ["Δώσε", "Χορήγησε"]
    for i in range(60):
        v = random.choice(give_verbs)
        n = random.choice(["παρακεταμόλη", "ιβουπροφένη", "αντιβιοτικό", "γάζα"])
        toks = v.split() + ["το", n]
        tags = ["O"] * len(v.split()) + ["O", "B-TYPE"]
        data.append({"tokens": toks, "tags": tags, "intent": "GIVE"})
        
    return data

# Hand authored minimal input
def generate_minimal():
    data = []
    # "η γάζα" - Wait, an intent needs a verb. But minimal commands might lack verbs? 
    # Usually in a hospital, a nurse might just say "γάζες" and expect FETCH.
    # The assignment says: 1-3 words, elliptical references.
    minimal_pairs = [
        (["Σύριγγα", "1ml"], ["B-TYPE", "B-SIZE"], "FETCH"),
        (["Τη", "μεγάλη", "γάζα"], ["O", "B-SIZE", "B-TYPE"], "FETCH"),
        (["Βάλε", "αυτό", "εδώ"], ["O", "O", "O"], "PLACE"),
        (["Άνοιξε", "το"], ["O", "O"], "OPEN"),
        (["Δώσε", "εκείνο"], ["O", "O"], "GIVE"),
        (["Παρακεταμόλη", "ΜΕΘ"], ["B-TYPE", "B-ZONE"], "FETCH"),
        (["Έλεγξε", "τα", "ληγμένα"], ["O", "O", "B-STATE"], "INSPECT"),
        (["Βελόνα", "21g"], ["B-TYPE", "B-SIZE"], "FETCH"),
        (["Φέρε", "το", "μικρό"], ["O", "O", "B-SIZE"], "FETCH"),
        (["Ληγμένο", "είναι;"], ["B-STATE", "O"], "INSPECT"),
        (["Κλείστο"], ["O"], "CLOSE"),
        (["Αποθήκη", "γάζες"], ["B-ZONE", "B-TYPE"], "FETCH"),
        (["Δώσε", "το", "μεγάλο"], ["O", "O", "B-SIZE"], "GIVE")
    ]
    
    # Generate 150 instances by repeating and slightly varying
    for _ in range(150):
        toks, tags, intent = random.choice(minimal_pairs)
        data.append({"tokens": list(toks), "tags": list(tags), "intent": intent})
        
    return data


def generate_agent_examples():
    examples = []
    items = [("σύριγγες", "5ml"), ("γάζες", "5x5"), ("βελόνες", "21g")]
    templates = {
        "CHECK_STOCK": ["Πόσες {item} {size} απομένουν", "Έχουμε αρκετές {item} {size}",
                        "Υπάρχουν διαθέσιμες {item} {size} στη ΜΕΘ", "Έλεγξε το απόθεμα σε {item} {size}"],
        "LOCATE": ["Πού φυλάσσονται οι {item} {size}", "Εντόπισε τις {item} {size}",
                   "Βρες σε ποια ζώνη βρίσκονται οι {item} {size}", "Πού θα βρω {item} {size}"],
    }
    for intent, forms in templates.items():
        for form in forms:
            for item, size in items:
                tokens = form.format(item=item, size=size).split()
                labels = {item: "B-TYPE", size: "B-SIZE", "ΜΕΘ": "B-ZONE"}
                examples.append({"tokens": tokens, "tags": [labels.get(t, "O") for t in tokens], "intent": intent})
    return examples


def normalize_utterance(example):
    return " ".join(example["tokens"]).casefold()


def template_group(example):
    """Group slot-equivalent templates so near-identical examples cannot leak."""
    parts = []
    for token, tag in zip(example["tokens"], example["tags"]):
        parts.append(f"<{tag[2:]}>") if tag.startswith("B-") else parts.append(token.casefold())
    return example["intent"] + "|" + " ".join(parts)


def deduplicate_examples(examples):
    unique = {}
    for example in examples:
        key = normalize_utterance(example)
        if key in unique:
            old = unique[key]
            if old["intent"] != example["intent"] or old["tags"] != example["tags"]:
                raise ValueError(f"Conflicting annotations for duplicate command: {key}")
            continue
        unique[key] = example
    return list(unique.values())


def grouped_split(examples, seed=42):
    """Keep each intent + slot-normalized template family in one split."""
    by_intent = {}
    for example in examples:
        by_intent.setdefault(template_group(example), []).append(example)
    intent_groups = {}
    for group in by_intent.values():
        intent_groups.setdefault(group[0]["intent"], []).append(group)
    partitions = [[], [], []]
    rng = random.Random(seed)
    for intent, groups in sorted(intent_groups.items()):
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)
        intent_count = sum(len(group) for group in groups)
        targets = [intent_count * 0.70, intent_count * 0.15, intent_count * 0.15]
        counts = [0, 0, 0]
        # For intents with at least three distinct families, reserve one family
        # in each split, then balance remaining rows as closely as family sizes allow.
        initial = min(3, len(groups))
        for split_index, group in enumerate(groups[:initial]):
            partitions[split_index].extend(group)
            counts[split_index] += len(group)
        for group in groups[initial:]:
            split_index = min(
                range(3),
                key=lambda index: abs((targets[index] - counts[index] - len(group)) / max(targets[index], 1)),
            )
            partitions[split_index].extend(group)
            counts[split_index] += len(group)
    return partitions

def main():
    templates = generate_templates()
    minimal = generate_minimal()
    
    raw_dataset = templates + minimal
    dataset = deduplicate_examples(raw_dataset)
    train, val, test = grouped_split(dataset, seed=42)
    
    extra_splits = grouped_split(deduplicate_examples(generate_agent_examples()))
    for split, extra in zip((train, val, test), extra_splits):
        split.extend(extra)

    os.makedirs("data", exist_ok=True)
    with open("data/train.json", "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False, indent=2)
    with open("data/val.json", "w", encoding="utf-8") as f:
        json.dump(val, f, ensure_ascii=False, indent=2)
    with open("data/test.json", "w", encoding="utf-8") as f:
        json.dump(test, f, ensure_ascii=False, indent=2)
        
    desc = """# MedBot Dataset Description

The supplied archive contained 600 annotated records (420 train, 90 validation,
90 test). Those records reduced to 275 distinct utterances and leaked exact
commands across every split. The generator now removes exact duplicates before
creating usable, intent-stratified model splits. Five additional close-command
formulations yield 280 baseline records. The extension adds 24 unique stock and location requests.

- **Current usable records**: 304 unique commands across eight intents.
- **Generation method**: combinatorial Greek hospital templates and authored
  short/elliptical requests.
- **Labels**: `intent` and token-aligned BIO tags (`TYPE`, `SIZE`, `STATE`, `ZONE`).
- **Splits**: grouped by intent and slot-normalized template to prevent both
  exact-command and template-family leakage. Family sizes make the final split
  counts approximate rather than exactly 70/15/15; use the audit output as the
  source of exact counts.
- **Seed**: 42.
- **Leakage rule**: identical utterances are deduplicated and template families
  are assigned as a whole to one split.
  The original 600 rows are archived in
  `data/legacy_original/` for audit only, not for model training or evaluation.

Complex, ambiguous, context-dependent and conditional tool-use scenarios are
annotated separately in `data/agent_scenarios.json` because their gold labels
include ordered plans and execution outcomes.
"""
    with open("data/description.md", "w", encoding="utf-8") as f:
        f.write(desc)
        
if __name__ == "__main__":
    main()
