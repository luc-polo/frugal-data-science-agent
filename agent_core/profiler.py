"""Build a compact description of the CSV files attached to a task."""

from __future__ import annotations

import csv
import re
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


def build_data_card(objective: str, file_paths: list[str]) -> tuple[str, dict]:
    """Return the LLM's data card and the pandas settings for read_table().

    The function follows seven steps:

    1. Find ``data_dictionary.csv`` and keep its content unchanged.
    2. Inspect every other attached CSV file.
    3. Detect each file's separator and decimal convention.
    4. Report its dimensions and physical column names.
    5. Include its first two or three raw data rows.
    6. Identify observed placeholders and missing-value rules from the objective.
    7. Match each rule to a column using the data dictionary.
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
    # A general declaration applies to all columns. Numeric rules below are column-specific.
    declared = re.findall(r"""\bMissing values are written ['"]([^'"]+)['"](?=[.;]|$)""", objective, re.I)
    csv_settings = {}
    descriptions = {}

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
        # Detect each format once for both the data card and read_table().
        values = [cell.strip() for row in data_rows for cell in row]
        decimal_format = _detect_decimal_format(values)
        observed = {value for value in values if value.lower() in MISSING_TOKENS}
        markers = sorted(DEFAULT_MARKERS | observed | set(declared))
        csv_settings[path.name] = {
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
    return "\n".join(sections), csv_settings
