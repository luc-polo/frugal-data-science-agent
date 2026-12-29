"""Ask for field bindings. Keep aggregations, filters and verified joins in Python."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from .bindings import IDENTIFIER, column_messages, matches, parse_columns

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
            match = exact or matches(label, local)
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


def make_table_request(objective, file_paths, csv_settings):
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
