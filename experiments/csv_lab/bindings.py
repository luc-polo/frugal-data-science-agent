"""Shared dictionary checks for LLM-proposed CSV fields."""
import json
import re

IDENTIFIER = re.compile(r"\b(?:identifier|id)\b|^[\w ]+ number$", re.I)
_FENCE = re.compile(r"\s*```(?:json|python)?\s*(.*?)\s*```\s*", re.I | re.S)


def words(text):
    return set(re.findall(r"\w+", text.lower())) - {
        "a", "an", "the", "of", "for", "on", "in", "to", "number", "and",
    }


def matches(label, columns):
    """Best literal matches. Ties and synonyms are left to the LLM."""
    terms = words(label)
    scores = {key: len(terms & words(desc)) for key, desc in columns.items()}
    best = max(scores.values(), default=0)
    return [key for key, score in scores.items() if score and score == best]


def parse_columns(reply, columns, count):
    """Accept only a complete array of distinct, schema-checked column names."""
    if not isinstance(reply, str):
        return None
    fenced = _FENCE.fullmatch(reply)
    try:
        keys = json.loads(fenced[1] if fenced else reply)
    except ValueError:
        return None
    if not isinstance(keys, list) or len(keys) != count:
        return None
    for i, key in enumerate(keys):
        if not isinstance(key, str):
            return None
        if key not in columns:
            same = [c for c in columns if c.casefold() == key.casefold()]
            if len(same) != 1:
                return None
            keys[i] = same[0]
    return keys if len(set(keys)) == count else None


def column_messages(labels, columns):
    schema = "\n".join(f"{key}: {desc}" for key, desc in columns.items())
    return [
        {"role": "system", "content": (
            "Match each requested field to the exact case-sensitive column name in the schema. "
            "Return only a JSON array of column names in the requested order."
        )},
        {"role": "user", "content": (
            f"Schema (name: description)\n{schema}\n\n"
            f"Requested fields: {json.dumps(labels)}\n"
            f"Return exactly {len(labels)} column names."
        )},
    ]


def literal(request):
    """Use only unique best word matches. Abstain on ties or missing synonyms."""
    choices = [matches(label, request.schema) for label in request.labels]
    return json.dumps([c[0] for c in choices]) if all(len(c) == 1 for c in choices) else ""
