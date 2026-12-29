"""Plan supported table operations and prepare a compact prompt for other table questions."""

import csv
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


# Check model-selected column names against the CSV dictionary

IDENTIFIER = re.compile(r"\b(?:identifier|id)\b|^[\w ]+ number$", re.I)
_FENCE = re.compile(r"\s*```(?:json|python)?\s*(.*?)\s*```\s*", re.I | re.S)


def _column_words(text):
    return set(re.findall(r"\w+", text.lower())) - {
        "a", "an", "the", "of", "for", "on", "in", "to", "number", "and",
    }


def _column_matches(label, columns):
    """Best literal matches. Ties and synonyms are left to the LLM."""
    terms = _column_words(label)
    scores = {key: len(terms & _column_words(desc)) for key, desc in columns.items()}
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


# Basic aggregations, filters and joins

_AGG = {"average": "mean()", "mean": "mean()", "total": "sum()", "sum": "sum()",
        "median": "median()", "maximum": "max()", "minimum": "min()",
        "largest": "max()", "smallest": "min()"}
_COMPARISONS = {"at least": ">=", "at most": "<=", "strictly less than": "<",
                "strictly greater than": ">", "greater than": ">", "less than": "<"}
_GROUP = {"largest": "v.max()", "smallest": "v.min()",
          "difference between the largest and the smallest": "v.max() - v.min()"}
_NAME = r"[\w -]+?"
# One population, optionally related to a lookup table. Never swallow a
# second condition as part of the population name or unit.
_POPULATION = r"(?:all |the )?[\w-]+(?: (?:that )?belong to (?:a |an |the )?[\w-]+)?"


@dataclass
class TableRequest:
    fields: dict[str, str]
    columns: dict[str, tuple[str, str]]
    settings: dict
    lines: list[str]

    @property
    def labels(self):
        return list(self.fields.values())

    @property
    def schema(self):
        return {key: desc for key, (_, desc) in self.columns.items()}

    @property
    def messages(self):
        return column_messages(self.labels, self.schema)

    def program(self, reply):
        keys = parse_columns(reply, self.columns, len(self.fields))
        if keys is None:
            return None
        bindings = dict(zip(self.fields, keys))
        for role, name in bindings.items():
            label = self.fields[role].casefold()
            owner, desc = self.columns[name]
            # A normalized key is already used by the join. It can share
            # words with the attribute we need from the lookup table.
            join_key = self.settings[owner].get("join_key", {}).get("column")
            if name == join_key:
                return None
            local = {k: d for k, (f, d) in self.columns.items() if f == owner and k != join_key}
            exact = [k for k, (_, d) in self.columns.items() if d.casefold() == label]
            if len(exact) > 1:
                return None
            match = exact or _column_matches(label, local)
            if (match and name not in match) or IDENTIFIER.search(desc):
                return None
            if " per " in label and " per " not in desc.casefold():
                return None
        if len(self.settings) == 1:
            filename, = self.settings
            start = [f"df = tables[{filename!r}]"]
        else:
            # Put the dimension on the right, independent of input file order.
            lookup = self.columns[bindings["condition"]][0]
            primary, = self.settings.keys() - {lookup}
            if "measure" in bindings and self.columns[bindings["measure"]][0] != primary:
                return None
            left, right = (self.settings[f]["join_key"]["column"] for f in (primary, lookup))
            start = [
                f"df = tables[{primary!r}].merge(tables[{lookup!r}], left_on={left!r}, "
                f"right_on={right!r}, how='inner', validate='many_to_one')",
                f"if len(df) != len(tables[{primary!r}]): raise ValueError('Unmatched join keys')",
            ]
        # Only schema keys appear in the runner, quoted as literals. No model code.
        return "\n".join(start + [f"{k} = {v!r}" for k, v in bindings.items()] + self.lines)


def _condition(population, fields):
    if re.fullmatch(_POPULATION, population, re.I):
        return []
    numeric = re.fullmatch(
        rf"{_POPULATION} with (?:an? |the )?({_NAME})(?: of)? "
        rf"({'|'.join(_COMPARISONS)}) (-?\d+(?:\.\d+)?)(?: [a-z%²°/-]+){{0,3}}", population, re.I)
    category = re.fullmatch(rf"""{_POPULATION} whose ({_NAME}) is ['"]([^'"]+)['"]""", population, re.I)
    if numeric and not re.search(r"\b(?:and|or|except|before|after|in|from|during)\b", population, re.I):
        fields["condition"] = numeric[1]
        comparison = f"{_COMPARISONS[numeric[2].lower()]} {float(numeric[3])!r}"
    elif category:
        fields["condition"] = category[1]
        comparison = f"== {category[2]!r}"
    else:
        return None
    return [f"df = df[df[condition] {comparison}]"]


def _parse(question, context):
    """Recognize complete operations only. Unrecognized clauses defer to codegen."""
    fields = {}
    question = re.sub(r" \(in [^()]+\)$", "", question, flags=re.I)
    group = re.fullmatch(r"what is the (.+?) of these values", question, re.I)
    if group and group[1].lower() in _GROUP:
        by = re.search(rf"\bcompute the (\w+) ({_NAME}) for each (year of the )?({_NAME})\.", context, re.I)
        if not by or by[1].lower() not in {*_AGG, "number"}:
            return None
        group_key = "df[group].dt.year" if by[3] else "df[group]"
        if by[1].lower() == "number":
            if not re.fullmatch(r"of [\w-]+", by[2], re.I):
                return None
            reduce = ".size()"
        else:
            fields["measure"] = by[2]
            reduce = f"[measure].{_AGG[by[1].lower()]}"
        fields["group"] = by[4]
        where = re.findall(r"\bconsider only (.+?)\.(?: |$)", context, re.I)
        if len(where) > 1:
            return None
        lines = _condition(where[0], fields) if where else []
        if lines is None:
            return None
        return fields, lines + [
            f"v = df.groupby({group_key}){reduce}",
            f"RESULT = {_GROUP[group[1].lower()]}",
        ]

    if re.search(r"\b(?:for each|consider only|group by|per group)\b", context, re.I):
        return None
    missing = re.fullmatch(rf"for how many [\w-]+ is the ({_NAME}) missing(?: or not recorded)?", question, re.I)
    recorded = re.fullmatch(rf"how many [\w-]+ have an? recorded ({_NAME})", question, re.I)
    if missing or recorded:
        return {"measure": (missing or recorded)[1]}, [
            "RESULT = df[measure].isna().sum()" if missing else "RESULT = df[measure].count()"
        ]

    count = re.fullmatch(r"how many (.+)", question, re.I)
    ratio = re.fullmatch(r"what is its (\w+)(?: value)? over (.+)", question, re.I)
    aggregate = re.fullmatch(
        r"what is the (\w+) ([\w -]+?) (?:over|of) ((?:(?:all|the) )?[\w-]+(?: (?:with|whose|that) .+)?)",
        question, re.I)
    if count:
        lines = _condition(count[1], fields)
        if not lines:
            return None
        return fields, lines + ["RESULT = len(df)"]
    if ratio and ratio[1].lower() in _AGG:
        division = re.search(rf"\((?:the )?({_NAME}) divided by (?:the )?({_NAME})\)", context, re.I)
        if not division:
            return None
        fields.update(measure=division[1], denominator=division[2])
        expression = "(df[measure] / df[denominator])"
    elif aggregate and aggregate[1].lower() in _AGG:
        fields["measure"] = aggregate[2]
        expression = "df[measure]"
    else:
        return None
    lines = _condition(ratio[2] if ratio else aggregate[3], fields)
    if lines is None:
        return None
    method = _AGG[(ratio or aggregate)[1].lower()]
    return fields, lines + [f"RESULT = {expression}.{method}"]


def _simple_table_request(objective, file_paths, csv_settings):
    dictionary = next((Path(p) for p in file_paths if Path(p).name == "data_dictionary.csv"), None)
    if not dictionary:
        return None
    data = {n: v for n, v in csv_settings.items() if n != dictionary.name}
    if len(data) != 1 and (len(data) != 2 or not all("join_key" in v for v in data.values())):
        return None
    text = " ".join(objective.split())
    questions = re.findall(r"(?:^|(?<=\. ))((?:what is|(?:for )?how many) [^?]+)\?", text, re.I)
    if len(questions) != 1:
        return None
    context = text.replace(questions[0] + "?", "")
    modifiers = re.sub(r"\b(?:consider only|difference between)\b", "", text, flags=re.I)
    if re.search(r"\b(?:except|exclud\w+|restrict\w*|only|filter\w*|weighted|among|where|before|after|"
                 r"between|during|since|ignore rows|omit)\b", modifiers, re.I):
        return None
    parsed = _parse(questions[0], context)
    if not parsed:
        return None
    fields, lines = parsed
    if len(data) == 2 and ("condition" not in fields or "belong to" not in questions[0].lower()):
        return None
    if any(re.search(r"\b(?:by|of the|and|or|before|after|with|whose)\b", v, re.I)
           for v in fields.values()):
        return None
    columns = {}
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=csv_settings[dictionary.name]["sep"]):
            filename, key = row["file"], row["column"]
            if filename in data and key in data[filename]["na_values"]:
                if key in columns:
                    return None
                columns[key] = (filename, row["description"])
    if len(columns) != sum(len(s["na_values"]) for s in data.values()):
        return None
    decimals = re.search(r"\b(\d+) decimals?\b", text, re.I)
    if decimals:
        lines.append(f"RESULT = round(float(RESULT), {int(decimals[1])})")
    return TableRequest(fields, columns, data, lines)


# Table conditions, including date and category comparisons

_NUMBER = {
    "at least": ">=", "at most": "<=", "greater than": ">", "more than": ">",
    "less than": "<", "below": "<", "above": ">", "equal to": "==",
}
_DATE_COMPARISONS = {"before": "<", "after": ">", "on or before": "<=", "on or after": ">=", "on": "=="}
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
    terms = _column_words(re.sub(r"\bborn\b", "birth", label, flags=re.I)) - {"date", "year", "day"}
    choices = _column_matches(" ".join(terms), dates) if terms else list(dates)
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
        return Predicate(dates[key], frozenset({key}), _DATE_COMPARISONS[op.lower()], day, ".dt.normalize()")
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
    if not _column_words(label) or re.search(r"\b(?:with|whose|have|has|in|above|below)\b", label, re.I):
        return None
    columns = {k: v for k, v in descriptions.items() if k not in date_formats and not IDENTIFIER.search(v)}
    keys = _column_matches(label, columns) or list(columns)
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


# Statistics, derived values and grouped summaries

@dataclass
class CheckedRequest(TableRequest):
    allowed: dict[str, set[str]]

    def program(self, reply):
        keys = parse_columns(reply, self.columns, len(self.fields))
        if keys is None:
            return None
        for role, key in zip(self.fields, keys):
            if role in self.allowed and key not in self.allowed[role]:
                return None
        return super().program(reply)


def _statistic(text):
    """Return a pandas reducer and its input label. Ambiguous variance conventions abstain."""
    percentile = re.fullmatch(
        r"(\d+(?:\.\d+)?)(?:st|nd|rd|th) percentile of (?:the )?([\w -]+)"
        r"(?: \(linear interpolation[^()]*\))?", text, re.I)
    if percentile and 0 <= float(percentile[1]) <= 100 and not re.search(
        r"\b(?:or|nearest|higher|lower|midpoint)\b", text, re.I
    ):
        return f"quantile({float(percentile[1])/100!r}, interpolation='linear')", percentile[2]
    spread = re.fullmatch(
        r"(?:(sample|population) )?(standard deviation|variance) of (?:the )?([\w -]+?)"
        r"(?: \((sample|population)\b[^()]*\))?", text, re.I)
    if spread and (spread[1] or spread[4]):
        if spread[1] and spread[4] and spread[1].lower() != spread[4].lower():
            return None
        method = "var" if spread[2].lower() == "variance" else "std"
        ddof = int((spread[1] or spread[4]).lower() == "sample")
        divisor = re.search(r"\bdivid(?:ing|ed) by (.+?)\)", text, re.I)
        if divisor:
            explicit = re.sub(r"\s+", "", divisor[1]).replace("−", "-").lower()
            if explicit != ("n-1" if ddof else "n"):
                return None
        return f"{method}(ddof={ddof})", spread[3]
    word, _, label = text.partition(" ")
    if word.lower() in _AGG and re.fullmatch(r"[\w -]+", label):
        return _AGG[word.lower()], label
    return None


def _derived(context, descriptions, units, dates):
    """Identify operands in a stated formula, or a denominator with an explicit unit."""
    formula = re.search(
        r"\((?:the )?([\w -]+?) (divided by|multiplied by|times|plus|minus) (?:the )?([\w -]+)\)",
        context, re.I)
    if formula:
        op = {"divided by": "/", "multiplied by": "*", "times": "*", "plus": "+", "minus": "-"}
        return {"measure": formula[1], "operand": formula[3]}, op[formula[2].lower()], {}
    # Only use a per-unit denominator when one column is expressed in that unit.
    rate = re.search(r"\bconsider (?:the )?([\w -]+?) per ([\w -]+?)\.", context, re.I)
    if rate:
        unit = rate[2].lower().split(" of ")[0].removesuffix("s")
        candidates = [k for k, u in units.items() if u.lower().removesuffix("s") == unit]
        if len(candidates) == 1:
            key, = candidates
            return {"measure": rate[1], "operand": descriptions[key]}, "/", {"operand": {key}}
    interval = re.search(
        r"\b(?:number of days|days elapsed) (?:between|from) (?:the )?([\w -]+?) (?:and|to) "
        r"(?:the )?([\w -]+?)(?:\.|\))", context, re.I)
    if interval and len(dates) >= 2:
        return ({"measure": interval[2], "operand": interval[1]}, "days",
                {"measure": set(dates), "operand": set(dates)})
    return None


def _where(population, fields, allowed, descriptions, dates):
    if re.fullmatch(r"(?:(?:the|all) )?[\w-]+", population, re.I):
        return []
    pred = parse_condition(population, descriptions, dates)
    if pred is None:
        return None
    fields["condition"] = pred.label
    allowed["condition"] = {k for k in descriptions if pred.valid(k)}
    return [f"df = df[{pred.expression('condition')}]"]


def _aggregate(question, context, descriptions, dates, units):
    if re.search(r"\b(?:for each|consider only|per group|rank the)\b", context, re.I):
        return None
    # Keep phrases such as 'number of items' together and never swallow a
    # condition like 'of the north site' into a measure label.
    parts = re.fullmatch(r"what is (?:the|its) (.+?) over ((?:all|the) .+)", question, re.I)
    if not parts:
        parts = re.fullmatch(r"what is (?:the|its) (.+?) of ((?:all|the) .+)", question, re.I)
    if not parts:
        return None
    spec, population = parts.groups()
    if question.lower().startswith("what is its "):
        method = _AGG.get(spec.lower().removesuffix(" value"))
        derived = _derived(context, descriptions, units, dates)
        if not method or not derived:
            return None
        fields, op, allowed = derived
        if op == "days":
            expr = "(df[measure] - df[operand]).dt.days"
        elif op == "/":
            expr = "(df[measure] / df[operand].replace(0, float('nan')))"
        elif op == "-" and dates:
            expr = "(df[measure] - df[operand])"
            if re.search(r"\b(?:in days|number of days|days elapsed)\b", context, re.I):
                allowed = {"measure": set(dates), "operand": set(dates)}
                expr += ".dt.days"
        else:
            expr = f"(df[measure] {op} df[operand])"
    else:
        stat = _statistic(spec)
        if not stat:
            return None
        method, label = stat
        fields, allowed = {"measure": label}, {}
        expr = "df[measure]"
    lines = _where(population, fields, allowed, descriptions, dates)
    if lines is None:
        return None
    return fields, lines + [f"RESULT = {expr}.{method}"], allowed


def _group(question, context, descriptions, dates, joined):
    fields, allowed = {}, {}
    rank = re.fullmatch(r"what is the rank of (?:the )?(.+)", question, re.I)
    if rank and not joined:
        order = re.search(
            r"\brank the ([\w -]+?) values by the (.+?), from (highest|lowest) \(rank 1\) to "
            r"(lowest|highest)\.", context, re.I)
        if not order or order[3].lower() == order[4].lower():
            return None
        stat = _statistic(order[2])
        group_label = order[1]
        target = coded_value(rank[1], descriptions)
        if not target:
            return None
        key, value = target
        allowed["group"] = {key}
        ascending = order[3].lower() == "lowest"
        if re.search(r"\b(?:tie|ties|tied|dense|tie-break)\b", context, re.I):
            return None
        result = f"v.rank(method='min', ascending={ascending}).loc[{value!r}]"
        group_key = "df[group]"
    else:
        outer = re.fullmatch(r"what is the (.+?)(?: of these values| value)", question, re.I)
        if not outer or outer[1].lower() not in _GROUP:
            return None
        result = _GROUP[outer[1].lower()]
        if joined:
            by = re.search(r"\bgroup the [\w-]+ by the ([\w -]+?) of their [\w -]+? "
                           r"and compute the ([\w -]+?) per group\.", context, re.I)
            if not by or "consider only" in context.lower():
                return None
            stat, group_label = _statistic(by[2]), by[1]
            # TableRequest treats 'condition' as the lookup column for a checked join.
            group_key = "df[condition]"
        else:
            by = re.search(r"\bcompute the (.+?) for each (year of the )?([\w -]+?)\.", context, re.I)
            if not by:
                return None
            stat, group_label = _statistic(by[1]), by[3]
            if re.fullmatch(r"number of [\w-]+", by[1], re.I):
                stat = ("size()", None)
            group_key = "df[group].dt.year" if by[2] else "df[group]"
            if by[2]:
                allowed["group"] = set(dates)
    if not stat:
        return None
    method, measure = stat
    if measure:
        fields["measure"] = measure
    fields["condition" if joined else "group"] = group_label
    clauses = re.findall(r"\bconsider only (.+?)\.(?: |$)", context, re.I)
    if len(clauses) != len(re.findall(r"\bconsider only\b", context, re.I)) or len(clauses) > 1:
        return None
    lines = _where(clauses[0], fields, allowed, descriptions, dates) if clauses else []
    if lines is None:
        return None
    series = "[measure]" if measure else ""
    lines += [f"v = df.groupby({group_key}){series}.{method}", f"RESULT = {result}"]
    return fields, lines, allowed


def make_table_request(objective, file_paths, csv_settings):
    text = " ".join(objective.split())
    if re.search(r"\b(?:except|exclud\w+|weighted|restrict\w*|omit|ignore rows|filter\w*)\b", text, re.I):
        return None
    if re.search(r"\bonly\b", re.sub("consider only ", "", text, flags=re.I), re.I):
        return None
    if re.search(r"(?:^|[.!?] )(?:keep|retain|select|use|discard|remove|include)\b"
                 r"(?! one copy)[^.!?]*\b(?:where|with|whose|in|from|before|after|that)\b", text, re.I):
        return None
    if not re.search(r"\b(?:divided by|multiplied by|minus|plus|times)\b", text, re.I):
        basic = _simple_table_request(objective, file_paths, csv_settings)
        if basic:
            return basic
    dictionary = next((Path(p) for p in file_paths if Path(p).name == "data_dictionary.csv"), None)
    if not dictionary:
        return None
    data = {n: s for n, s in csv_settings.items() if n != dictionary.name}
    joined = len(data) == 2 and all("join_key" in s for s in data.values())
    if len(data) != 1 and not joined:
        return None
    questions = re.findall(r"(?:^|(?<=\. ))((?:among |what is |how many )[^?]+)\?", text, re.I)
    if len(questions) != 1:
        return None
    context = text.replace(questions[0] + "?", "")
    question = re.sub(r" \(in [^()]+\)$", "", questions[0], flags=re.I)
    if questions[0].lower().endswith("(in days)"):
        context += " in days"
    columns, units = {}, {}
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=csv_settings[dictionary.name]["sep"]):
            filename, key = row["file"], row["column"]
            if filename in data and key in data[filename]["na_values"]:
                if key in columns or not row["description"]:
                    return None
                columns[key] = (filename, row["description"])
                units[key] = row.get("unit") or ""
    if len(columns) != sum(len(s["na_values"]) for s in data.values()):
        return None
    descriptions = {k: d for k, (_, d) in columns.items()}
    dates = {k: fmt for s in data.values() for k, fmt in s.get("date_formats", {}).items()}
    parsed = _group(question, context, descriptions, dates, joined)
    if not joined and not parsed and "consider only" not in context.lower():
        pred = parse_filter(question, descriptions, dates)
        if pred:
            fields, lines, guards = pred
            parsed = fields, lines, {role: {k for k in descriptions if guard.valid(k)}
                                     for role, guard in guards.items()}
        else:
            parsed = _aggregate(question, context, descriptions, dates, units)
    if not parsed:
        return None
    fields, lines, allowed = parsed
    if not all(allowed.values()) or any(re.search(r"\b(?:and|or|whose|with|where)\b", label, re.I)
                                        for label in fields.values()):
        return None
    decimals = re.search(r"\b(\d+) decimals?\b", text, re.I)
    if decimals:
        lines.append(f"RESULT = round(float(RESULT), {int(decimals[1])})")
    return CheckedRequest(fields, columns, data, lines, allowed)


# Shorter fallback prompt for tables with a known layout

def ready_frame(question, files, settings):
    """Expose the actual physical keys and prepared dates. Refuse uncertain joins."""
    dictionary = next((Path(p) for p in files if Path(p).name == "data_dictionary.csv"), None)
    if not dictionary:
        return None
    data = {n: v for n, v in settings.items() if n != dictionary.name}
    lines = ["import pandas as pd", "import numpy as np"]
    if len(data) == 1:
        name, = data
        lines.append(f"df = tables[{name!r}]")
    elif len(data) == 2 and all("join_key" in v for v in data.values()):
        left, right = data
        if data[left]["na_values"].keys() & data[right]["na_values"].keys():
            return None
        a, b = [v["join_key"]["column"] for v in data.values()]
        lines.append(f"df = tables[{left!r}].merge(tables[{right!r}], left_on={a!r}, right_on={b!r})")
    else:
        return None
    schema = []
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=settings[dictionary.name]["sep"]):
            name, key = row["file"], row["column"]
            if name in data and key in data[name]["na_values"]:
                is_date = key in data[name].get("date_formats", {})
                unit = row.get("unit")
                note = " [datetime, use .dt]" if is_date else f" [{unit}]" if unit else ""
                schema.append(f"df[{key!r}] = {row['description']}{note}")
    if not schema:
        return None
    # Strip standalone file-format statements handled by the shared loader.
    skip = re.compile(
        r"(?:missing values are (?:written|left empty)|dates (?:in |are )|"
        r"[^.]+\.csv uses |in [^.]+\.csv, columns are separated |"
        r"some [\w -]+ appear twice in |[^.]+\.csv contains duplicated? rows|"
        r"the [\w -]+ values carry their unit|you are given .+with a data dictionary\.|"
        r"[^.]+\.csv lists .+data_dictionary\.csv describes its columns\.|"
        r"the attached files describe [^.]+\.$)", re.I)
    parts = re.split(r"(?<=[.!?])\s+", question)
    query = " ".join(s for s in parts if "?" in s or not skip.match(s))
    prompt = [
        {"role": "system", "content": (
            "Write concise pandas code for the question. Return only executable Python. "
            "The complete cleaned data is already in df. pandas as pd and numpy as np are ready. "
            "Use the given column names exactly. Never load a file, redefine df with sample data, "
            "or invent columns. Missing values are NaN, numbers have units stripped, percentages "
            "are in points. Drop missing values only from columns needed for the computation. "
            "Apply the row filters before computing statistics. End with RESULT = one numeric scalar."
        )},
        {"role": "user", "content": (
            "Columns of df" + (" (already joined)" if len(data) == 2 else "") + "\n"
            + "\n".join(schema) + "\n\nQuestion\n" + query + "\n\nUse at most 8 lines. Code only."
        )},
    ]
    return prompt, "\n".join(lines) + "\n"
