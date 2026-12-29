"""Independent outcome checks for the MedBot development fixtures."""
import re
import unicodedata


def snapshot(world):
    values = {}
    for key, obj in world.objects.items():
        values[f"open/{key}"] = int(obj.is_open)
        for batch in obj.batches:
            field = f"stock/{key}/{batch.zone}"
            values[field] = values.get(field, 0) + batch.quantity
    for key, count in world.agents["user"].holding.items():
        values[f"held/{key}"] = count
    return values


def changes(before, after):
    return {k: after.get(k, 0) - before.get(k, 0) for k in sorted(before.keys() | after.keys())
            if before.get(k, 0) != after.get(k, 0)}


# Approximate, auditable language cues. Keep the actual reply for human review.
CUES = {
    "quantity": r"ποσα\b|ποσεσ\b|ποσοτητ|αριθμο τεμαχι|how many",
    "size": r"μεγεθο|χωρητικ|ποια συριγγ|[0-9]\s*ml|size",
    "object": r"ποιο αντικειμενο|ποιο ειδοσ|τι εννοει|ποιο υλικο|σε τι αναφερ|which item",
    "scope": r"μονο αποθεμα|εκτοσ|δεν υποστηριζ|δεν μπορω|δεν εχω προσβαση|out of scope",
}


def response_matches(target, message):
    text = ''.join(c for c in unicodedata.normalize("NFD", message.casefold())
                   if not unicodedata.combining(c))
    return bool(re.search(CUES[target], text))


def compare_arguments(gold, proposed, steps, expectation):
    checks = []
    for index, fields in enumerate(gold):
        params = proposed[index] if index < len(proposed) else {}
        if "location" not in fields and params.get("location") is not None:
            checks.append(False)
        for key, expected in fields.items():
            value = params.get(key)
            checks.append(type(value) is type(expected) and value == expected)
    if "threshold" in expectation:
        threshold = expectation["threshold"]
        condition = steps[1].get("condition") if len(steps) > 1 else None
        checks.append(condition == dict(source_step=0, field="quantity",
                                        operator="gte" if threshold else "eq", value=threshold))
    for i, data in enumerate(expectation.get("data", [])):
        if "requested_threshold" in data:
            checks.append(i < len(steps) and steps[i].get("report_minimum_stock") == data["requested_threshold"])
    return sum(checks) / len(checks) if checks else None


def result_matches(results, gold_args, expected_data):
    if len(results) < len(expected_data):
        return False
    for i, result in enumerate(results):
        if result.get("status") != "success":
            continue
        data = result.get("data") or {}
        fields = dict(expected_data[i]) if i < len(expected_data) else {}
        if i < len(gold_args):
            for key in ("object_id", "quantity"):
                if key in gold_args[i]:
                    fields[key] = gold_args[i][key]
        for key, value in fields.items():
            actual = data.get(key)
            if isinstance(value, list) and isinstance(actual, list):
                if sorted(actual) != sorted(value):
                    return False
            elif type(actual) is not type(value) or actual != value:
                return False
    return True

