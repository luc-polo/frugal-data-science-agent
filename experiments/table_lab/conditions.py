"""Translate one complete table condition into a checked pandas mask."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime

from experiments.csv_lab.bindings import IDENTIFIER, matches, words

_NUMBER = {
    "at least": ">=", "at most": "<=", "greater than": ">", "more than": ">",
    "less than": "<", "below": "<", "above": ">", "equal to": "==",
}
_DATE = {"before": "<", "after": ">", "on or before": "<=", "on or after": ">=", "on": "=="}
_SUBJECT = r"(?:(?:the |all )?[\w-]+ (?:that )?)?"
_POSSESSION = _SUBJECT + r"(?:with|have|has|whose) (?:an? |the )?"
_UNIT = r"(?: ?(?:(?:square|cubic|thousand|million) )?[a-z%²³€°£$/-]+(?: per [a-z²³]+)?)?"


@dataclass(frozen=True)
class Predicate:
    label: str
    keys: frozenset[str]
    comparison: str
    value: str | float | int
    accessor: str = ""

    def valid(self, key: str) -> bool:
        return key in self.keys

    def expression(self, role: str) -> str:
        if not role.isidentifier():
            raise ValueError("Invalid column role")
        return f"(df[{role}]{self.accessor} {self.comparison} {self.value!r})"


def coded_value(text: str, descriptions: dict[str, str]) -> tuple[str, str] | None:
    """Match a complete value name and optional field suffix against codebooks."""
    text = re.sub(r"^the ", "", text.strip().casefold())
    found = []
    for key, desc in descriptions.items():
        book = re.fullmatch(r"(.+?),? coded \(([^()]+)\)", desc.strip(), re.I)
        if not book:
            continue
        for item in book[2].split(","):
            code, _, name = item.strip().partition(" ")
            name = name.strip().casefold()
            if not name or not code:
                continue
            suffix = text[len(name) + 1:]
            if text == name or (text.startswith(name + " ") and
                                re.search(rf"\b{re.escape(suffix)}\b", book[1], re.I)):
                found.append((key, code))
    return found[0] if len(found) == 1 else None


def _date(text, descriptions, date_formats):
    match = re.fullmatch(
        r"([\w -]+?) "
        r"(on or before|on or after|before|after|on|in|during) ([\w, -]+)", text, re.I)
    if not match:
        return None
    label, op, when = match.groups()
    label = re.sub("^" + _SUBJECT + r"(?:with|have|has|were|was) (?:an? |the )?", "", label, flags=re.I)
    if re.search(r"\b(?:and|or|with|whose|before|after|in|since|from)\b", label, re.I):
        return None
    dates = {k: v for k, v in descriptions.items() if k in date_formats}
    # "date" alone cannot establish that an installation date is a delivery date.
    # Require evidence for the event even when only one date column exists.
    terms = words(re.sub(r"\bborn\b", "birth", label, flags=re.I)) - {"date", "year", "day"}
    choices = matches(" ".join(terms), dates) if terms else list(dates)
    if len(choices) != 1:
        return None
    key, = choices
    if op.lower() in ("in", "during"):
        if re.fullmatch(r"\d{4}", when):
            return Predicate(dates[key], frozenset({key}), "==", int(when), ".dt.year")
        try:
            value = datetime.strptime(when, "%B %Y").strftime("%Y-%m")
        except ValueError:
            return None
        return Predicate(dates[key], frozenset({key}), "==", value, ".dt.strftime('%Y-%m')")
    for fmt in ("%B %d, %Y", "%d %B %Y", "%Y-%m-%d"):
        try:
            day = datetime.strptime(when, fmt).date().isoformat()
        except ValueError:
            continue
        return Predicate(dates[key], frozenset({key}), _DATE[op.lower()], day, ".dt.normalize()")
    return None


def parse_condition(text: str, descriptions: dict[str, str], date_formats: dict[str, str]) -> Predicate | None:
    """Recognize a single date, codebook, named category or numeric restriction."""
    text = " ".join(text.split())
    if re.search(r"\b(?:not|except|without|excluding|never|unless)\b", text, re.I):
        return None
    date = _date(text, descriptions, date_formats)
    if date:
        return date
    coded = re.fullmatch(_SUBJECT + r"(?:of|belong to|belongs to) (?:the )?([\w -]+)", text, re.I)
    if coded and (value := coded_value(coded[1], descriptions)):
        key, code = value
        return Predicate(descriptions[key].split(",")[0], frozenset({key}), "==", code)

    if re.search(r"\b(?:and|or|before|after|between|during|where|since|from|on)\b", text, re.I):
        return None
    numeric = re.fullmatch(
        _POSSESSION + rf"([\w -]+?)(?: of| is)? (?:strictly )?({'|'.join(_NUMBER)}) "
        r"(-?\d+(?:\.\d+)?)" + _UNIT, text, re.I)
    category = re.fullmatch(_POSSESSION + r"""([\w -]+?) (?:is|of) ['"]([^'"]+)['"]""", text, re.I)
    field = re.fullmatch(
        _SUBJECT + r"""(?:have|has|with) ['"]([^'"]+)['"] in (?:the )?([\w -]+?) (?:field|column)""",
        text, re.I)
    if numeric and math.isfinite(float(numeric[3])):
        label, comparison, value = numeric[1], _NUMBER[numeric[2].lower()], float(numeric[3])
    elif category or field:
        label, value = category.groups() if category else (field[2], field[1])
        comparison = "=="
    else:
        return None
    if not words(label) or re.search(r"\b(?:with|whose|have|has|in|above|below)\b", label, re.I):
        return None
    columns = {k: v for k, v in descriptions.items() if k not in date_formats and not IDENTIFIER.search(v)}
    keys = matches(label, columns) or list(columns)
    return Predicate(label, frozenset(keys), comparison, value) if keys else None


def parse_filter(question: str, descriptions: dict[str, str], date_formats: dict[str, str]):
    """Compile conditional proportions over complete cases, or a matching row count."""
    question = question.strip().removesuffix("?")
    count = re.fullmatch(r"how many (.+?)(?: are there)?", question, re.I)
    if count:
        event = parse_condition(count[1], descriptions, date_formats)
        if event:
            return {"event": event.label}, [f"RESULT = {event.expression('event')}.sum()"], {"event": event}
        return None
    ratio = re.fullmatch(
        r"among (.+), what (percentage|fraction|proportion)(?: \(between 0 and 1\))? (.+)",
        question, re.I)
    if not ratio:
        return None
    population = parse_condition(ratio[1], descriptions, date_formats)
    event = parse_condition(ratio[3], descriptions, date_formats)
    if not population or not event:
        return None
    scale = 100 if ratio[2].lower() == "percentage" else 1
    lines = [
        "df = df.dropna(subset=[population, event])",
        f"df = df[{population.expression('population')}]",
        "if df.empty: raise ValueError('Undefined conditional proportion')",
        f"RESULT = {event.expression('event')}.mean() * {scale}",
    ]
    return ({"population": population.label, "event": event.label}, lines,
            {"population": population, "event": event})
