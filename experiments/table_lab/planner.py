"""Extend the earlier column-binding experiment with table operations only."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from experiments.csv_lab.bindings import parse_columns
from experiments.csv_lab.table import (
    TableRequest, _AGG, _GROUP, make_table_request as simple_request,
)
from .conditions import coded_value, parse_condition, parse_filter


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
        basic = simple_request(objective, file_paths, csv_settings)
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
