"""Build a compact description of the CSV files attached to a task."""

from __future__ import annotations

import csv
import re
from datetime import datetime
from pathlib import Path


POSSIBLE_SEPARATORS = ",;\t|"
DEFAULT_MARKERS = {"?", "-", "missing"}
MISSING_TOKENS = DEFAULT_MARKERS | {"", "na", "n/a", "null", "none"}
MISSING_DEFINITION = re.compile(r"\s+means (?:it was )?(?:not recorded|missing)\b", re.I)


def _detect_separator(text: str) -> str:
    """Detect a CSV separator from the first few lines."""
    sample = "\n".join(text.splitlines()[:10])

    try:
        #csv.Sniffer examines the sample and looks for a repeated separator.
        #csv.Sniffer` is a prebuilt utility from Python’s standard csv module. It uses hand-written heuristics, not machine learning.
        return csv.Sniffer().sniff(sample, delimiters=POSSIBLE_SEPARATORS).delimiter 
    except csv.Error:
        # If automatic detection fails, use the separator seen most often in the header.
        header = sample.splitlines()[0] if sample else ""
        return max(POSSIBLE_SEPARATORS, key=header.count)


def _detect_decimal_format(values: list[str]) -> str:
    """Describe the decimal mark found in numeric-looking values."""

    #Creates a pattern matching values such as 12,50 or 12,50 €
    decimal_comma = re.compile(r"^[+-]?\d+,\d+(?:\s*[^\d].*)?$")
    decimal_point = re.compile(r"^[+-]?\d+\.\d+(?:\s*[^\d].*)?$")

    #Checks whether at least one complete value uses a decimal comma
    uses_comma = any(decimal_comma.fullmatch(value) for value in values)
    #Checks whether at least one uses a decimal point.
    uses_point = any(decimal_point.fullmatch(value) for value in values)

    if uses_comma and uses_point:
        return "mixed comma and point"
    if uses_comma:
        return "comma"
    if uses_point:
        return "point"
    return "not observed"


def _detect_date_format(values: set[str], objective: str) -> str | None:
    """Require one valid calendar format across all non-missing values."""
    if not values:
        return None
    sample = next(iter(values))
    if not re.fullmatch(r"(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})([ T]\d{2}:\d{2}(:\d{2})?)?", sample):
        return None

    fmt = "%Y-%m-%d"
    if "/" in sample:
        # A value like 03/04/2024 alone cannot tell us which part is the month.
        day_first = bool(re.search(r"DD/MM/YYYY|day/month/year", objective, re.I))
        month_first = bool(re.search(r"MM/DD/YYYY|month/day/year", objective, re.I))
        if day_first == month_first:
            return None
        fmt = "%d/%m/%Y" if day_first else "%m/%d/%Y"
    if len(sample) > 10:
        fmt += sample[10] + ("%H:%M" if len(sample) == 16 else "%H:%M:%S")

    try:
        if all(datetime.strptime(value, fmt).strftime(fmt) == value for value in values):
            return fmt
    except ValueError:
        return None
    return None


def _find_special_missing_rules(objective: str) -> list[str]:
    """Keep the original wording of missing-value rules for the prompt."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", objective)
        if MISSING_DEFINITION.search(sentence)
        or ("not recorded" in sentence.lower() and re.search(r"\d", sentence))
    ]


def _apply_missing_rules(rules: list[str], descriptions: dict, csv_settings: dict) -> None:
    """Apply a marker only when the rule identifies one file and column."""
    for rule in rules:
        definition = MISSING_DEFINITION.search(rule)
        if not definition:
            continue
        subject = rule[:definition.start()]
        # "The value -1 in the monthly rent column" or "A monthly rent of -1".
        match = re.fullmatch(r"(?:the )?value (.+?) in (?:the )?(.+?) column", subject, re.I)
        if match:
            marker, label = match.groups()
        else:
            match = re.fullmatch(r"(?:an? |the )?(.+) of (.+)", subject, re.I)
            if not match:
                continue
            label, marker = match.groups()

        label = label.strip("'\"` ").lower()
        matches = [key for key in descriptions if key[1].lower() == label]
        if not matches:
            # "Loan duration" can be described as "Duration of the loan".
            words = re.findall(r"[a-z0-9]+", label)
            if not words:
                continue
            matches = [
                key for key, description in descriptions.items()
                if all(re.search(rf"\b{word}(?:s|d|ed)?\b", description, re.I) for word in words)
            ]
        if len(matches) == 1:
            filename, column = matches[0]
            csv_settings[filename]["na_values"][column].append(marker.strip("'\"` "))


def _apply_join_rule(objective: str, tables: dict, csv_settings: dict) -> str | None:
    """Configure a join only if one column pair confirms the stated formatting rule."""
    if len(tables) != 2:
        return None

    lower = re.findall(
        r"\blower ?case in ([\w.-]+\.csv)|([\w.-]+\.csv) writes the [^.;]+? key in lower ?case",
        objective, re.I,
    )
    prefixes = re.findall(
        r"""\bIn ([\w.-]+\.csv),? the [^.;]+? key carries the prefix ['"]([^'"]+)['"]( and leading zeros)?""",
        objective, re.I,
    )
    if len(lower) + len(prefixes) != 1:
        return None
    if lower:
        source = lower[0][0] or lower[0][1]
        rule = {"uppercase": True}
    else:
        source, prefix, zeros = prefixes[0]
        rule = {"prefix": prefix, "strip_zeros": bool(zeros)}
    if source not in tables:
        return None
    other = next(name for name in tables if name != source)

    matches = []
    for column, values in tables[source].items():
        raw = set(values)
        if len(raw) < 2 or "" in raw or raw.intersection(csv_settings[source]["na_values"][column]):
            continue
        if lower:
            normalized = {value.upper() for value in raw}
        else:
            if not all(value.startswith(prefix) for value in raw):
                continue
            normalized = {value.removeprefix(prefix) for value in raw}
            if zeros:
                if not all(value.isdigit() for value in normalized):
                    continue
                normalized = {value.lstrip("0") or "0" for value in normalized}
        # Never collapse two different identifiers into one.
        if "" in normalized or len(normalized) != len(raw):
            continue

        for key, ids in tables[other].items():
            target = set(ids)
            if "" in target or target.intersection(csv_settings[other]["na_values"][key]):
                continue
            # Every transformed ID must exist, and one side must be a unique lookup.
            if not raw.isdisjoint(target) or not normalized.issubset(target):
                continue
            if len(target) == len(ids) or (len(raw) == len(values) and normalized == target):
                matches.append((column, key))

    if len(matches) != 1:
        return None
    column, key = matches[0]
    csv_settings[source]["join_key"] = {"column": column, **rule}
    csv_settings[other]["join_key"] = {"column": key}
    return (
        "Join keys in the preloaded tables are already normalized as strings. "
        f"Merge tables[{source!r}] on {column!r} with tables[{other!r}] on {key!r}."
    )


def build_data_card(objective: str, file_paths: list[str]) -> tuple[str, dict]:
    """Return the LLM's data card and the pandas settings for read_table().

    The function follows nine steps:

    1. Find ``data_dictionary.csv`` and keep its content unchanged.
    2. Inspect every other attached CSV file.
    3. Detect each file's separator, decimal convention and deduplication instructions.
    4. Report its dimensions and physical column names.
    5. Include its first two or three raw data rows.
    6. Identify observed placeholders and missing-value rules from the objective.
    7. Match each rule to a column using the data dictionary.
    8. Check the requested join key normalization against both files.
    9. Detect date formats after identifying missing values and join keys.
    """
    # Converts every path string into a Path object.
    paths = [Path(path) for path in file_paths]
    # Find the path of the dictionnary
    dictionary_path = next(
        (path for path in paths if path.name.lower() == "data_dictionary.csv"),
        None,
    )
    data_paths = [path for path in paths if path != dictionary_path]

    # Start constructing the card
    sections = ["DATA CARD"]
    special_missing_rules = _find_special_missing_rules(objective)
    # Only flag files explicitly named in a request to count each row once.
    deduplicate_files = re.findall(
        r"\b([\w.-]+\.csv)(?:\s+contains duplicated? rows(?:\s*\([^)]*\))?)?"
        r"\s*[:;]\s*(?:keep one copy of each|count each [^.;]+? once)\b",
        objective.lower(),
    )
    # A general declaration applies to all columns. Numeric rules below are column-specific.
    declared = re.findall(r"""\bMissing values are written ['"]([^'"]+)['"](?=[.;]|$)""", objective, re.I)
    csv_settings = {}
    descriptions = {}
    tables = {}

    # Iterate over all the data files in file_paths
    for path in data_paths:
        #Reads the complete file as text.
        text = path.read_text(encoding="utf-8-sig")
        #Calls our helper to detect ,, ;, tab, or |.
        separator = _detect_separator(text)

        # Parse the rows
        rows = list(csv.reader(text.splitlines(), delimiter=separator))
        # Removes completely empty rows.
        rows = [row for row in rows if any(cell.strip() for cell in row)]
        columns = rows[0] if rows else []
        data_rows = rows[1:]
        # Reuse these columns for join-key and date checks without rereading the file.
        if len(set(columns)) == len(columns) and all(len(row) == len(columns) for row in data_rows):
            tables[path.name] = dict(zip(columns, zip(*data_rows)))
        # Detect each format once for both the data card and read_table().
        values = [cell.strip() for row in data_rows for cell in row]
        decimal_format = _detect_decimal_format(values)
        observed = {value for value in values if value.lower() in MISSING_TOKENS}
        markers = sorted(DEFAULT_MARKERS | observed | set(declared))
        csv_settings[path.name] = {
            "deduplicate": path.name.lower() in deduplicate_files,
            "sep": separator,
            "decimal": "," if decimal_format == "comma" else ".",
            "na_values": {column: markers.copy() for column in columns},
        }
        for column in columns:
            descriptions[path.name, column] = ""

        missing_values = {value or "empty cell" for value in observed}
        missing_text = ", ".join(sorted(missing_values)) or "none observed"

        #Select sample rows
        raw_lines = [line for line in text.splitlines() if line.strip()]
        # Selects the first three data lines, excluding the header at position 0.
        sample_rows = raw_lines[1:4] 
        separator_text = "\\t" if separator == "\t" else separator

        #Add the file description
        sections.extend(
            [
                "",
                f"File: {path.name}",
                f"Preloaded DataFrame: tables[{path.name!r}]",
                f"Shape: {len(data_rows)} rows × {len(columns)} columns",
                f'Separator: "{separator_text}"',
                f"Decimal format: {decimal_format}",
                f"Columns: {', '.join(columns)}",
                f"Observed missing token: {missing_text}",
                "Sample rows:",
                #The * unpacks each sample row as a separate list item
                *(sample_rows or ["(no data rows)"]),
            ]
        )

        if csv_settings[path.name]["deduplicate"]:
            sections.append("The shape and samples are raw. The preloaded table has exact duplicate rows removed.")

    if special_missing_rules:
        sections.extend(
            [
                "",
                "Special missing-value rules from objective:",
                *special_missing_rules,
            ]
        )

    # Add the dictionary to the card
    if dictionary_path is not None:
        dictionary = dictionary_path.read_text(encoding="utf-8-sig").rstrip("\n")
        separator = _detect_separator(dictionary) if dictionary else ","
        csv_settings[dictionary_path.name] = {
            "sep": separator, "decimal": ".", "na_values": sorted(DEFAULT_MARKERS)
        }
        for entry in csv.DictReader(dictionary.splitlines(), delimiter=separator):
            key = entry.get("file"), entry.get("column")
            if key in descriptions:
                descriptions[key] = entry.get("description") or ""
        sections.extend(
            [
                "",
                "Column names, descriptions, and units for attached datafiles:",
                dictionary,
            ]
        )
    else:
        sections.extend(["", "Data dictionary: not provided"])

    _apply_missing_rules(special_missing_rules, descriptions, csv_settings)
    if len(data_paths) == 2:
        join_note = _apply_join_rule(objective, tables, csv_settings)
        if join_note:
            sections.extend(["", join_note])

    for name, table in tables.items():
        settings = csv_settings[name]
        for column, cells in table.items():
            if column == settings.get("join_key", {}).get("column"):
                continue
            observed = {cell.strip() for cell in cells}.difference(settings["na_values"][column])
            fmt = _detect_date_format(observed, objective)
            if fmt:
                settings.setdefault("date_formats", {})[column] = fmt
    return "\n".join(sections), csv_settings
