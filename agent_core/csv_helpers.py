"""Load CSVs into pandas DataFrames before the generated program runs."""

import ast


def _date_text_modes(code: str, columns: set[str]) -> dict[tuple[str | None, str], str]:
    """Find date columns that the recovered Python program needs as text."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return {}  # Let the runner report the original error.

    aliases = {}

    def reference(node):
        """Resolve tables['file.csv']['date'] and simple aliases to (file, column)."""
        if isinstance(node, ast.Name):
            return aliases.get(node.id, (None, None))
        if isinstance(node, ast.Subscript):
            if not isinstance(node.slice, ast.Constant):
                return reference(node.value)  # A row filter keeps the same table.
            if isinstance(node.value, ast.Name) and node.value.id == "tables":
                return node.slice.value, None
            return reference(node.value)[0], node.slice.value
        if isinstance(node, ast.Attribute):
            return reference(node.value)[0], node.attr  # df.date
        return None, None

    # Process statements in order in case a variable is reused for another table.
    nodes = [node for statement in tree.body for node in ast.walk(statement)]
    # Only a four-character slice starting at zero needs year-first text.
    year_slices = {
        node.value for node in nodes
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice)
        and ast.unparse(node.slice) in {":4", "0:4"}
    }
    modes = {}
    for node in nodes:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            aliases[node.targets[0].id] = reference(node.value)
        if isinstance(node, ast.Attribute) and node.attr == "str":
            name, column = reference(node.value)
            if column in columns:
                if node in year_slices:
                    modes.setdefault((name, column), "iso")
                else:
                    modes[name, column] = "raw"  # Other string operations take priority.
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "strptime" and node.args:
            for part in ast.walk(node.args[0]):
                name, column = reference(part)
                if column in columns:
                    modes[name, column] = "raw"
    return modes


def build_csv_helpers(csv_settings: dict, code: str = "") -> str:
    """Include CSV settings and the program's date exceptions in the runner."""
    columns = {col for settings in csv_settings.values() for col in settings.get("date_formats", {})}
    modes = _date_text_modes(code, columns) if columns else {}
    return f"_CSV_SETTINGS = {csv_settings!r}\n_DATE_TEXT = {modes!r}\n{_HELPERS}"


# The runner starts a fresh Python process, so it needs the helper's source.
_HELPERS = r"""
def read_table(name, **options):
    import pandas as pd

    defaults = dict(encoding="utf-8-sig", **_CSV_SETTINGS[name])
    defaults.update(options)
    deduplicate = defaults.pop("deduplicate", False)
    join = defaults.pop("join_key", {})
    date_formats = defaults.pop("date_formats", {})
    key = join.get("column")
    if key:
        # Keep both sides as text so pandas cannot discard significant zeros.
        defaults.setdefault("dtype", {key: "string"})
    df = pd.read_csv(name, **defaults)
    if deduplicate and not {"usecols", "index_col", "nrows"}.intersection(options):
        df = df.drop_duplicates(ignore_index=True)
    if name == "data_dictionary.csv" or "dtype" in options or "converters" in options:
        return df

    if key in df:
        if join.get("uppercase"):
            df[key] = df[key].str.upper()
        elif join.get("prefix"):
            df[key] = df[key].str.removeprefix(join["prefix"])
            if join["strip_zeros"]:
                df[key] = df[key].str.lstrip("0").replace("", "0")

    # Convert only when every nonmissing value is numeric with the same unit.
    for column in df.select_dtypes(include=["object", "string"]):
        if column == key or column in date_formats:
            continue
        text = (
            df[column].astype("string")
            .str.strip()
            .str.replace("−", "-", regex=False)
            .str.replace(r"(?<=\d)[ \u00a0\u202f]+(?=\d)", "", regex=True)
            .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
            .str.replace(r"^([+-]?)([$€£¥])\s*(.+)$", r"\1\3 \2", regex=True)
        )
        if options.get("thousands"):
            text = text.str.replace(options["thousands"], "", regex=False)
        parts = text.str.extract(
            r"^(?P<number>[+-]?(?:0|[1-9]\d*)(?:[.,]\d+)?(?:[eE][+-]?\d+)?)"
            r"\s*(?P<unit>[A-Za-z%$€£¥µμ°²³/]*)$"
        )
        if parts["unit"].nunique() != 1:
            continue
        numbers = parts["number"].str.replace(defaults.get("decimal", "."), ".", regex=False)
        converted = pd.to_numeric(numbers, errors="coerce")
        if converted.notna().equals(text.notna()):
            df[column] = converted.astype(float)

    # Parse each date column independently, preserving the original missing values.
    if "parse_dates" not in options:
        for column, fmt in date_formats.items():
            mode = _DATE_TEXT.get((name, column), _DATE_TEXT.get((None, column), "datetime"))
            if column not in df or mode == "raw":
                continue
            text = df[column].astype("string").str.strip()
            parsed = pd.to_datetime(text, format=fmt, errors="coerce")
            if parsed.notna().equals(text.notna()):
                if mode == "iso":
                    parsed = parsed.dt.strftime("%Y-%m-%d %H:%M:%S" if "%H" in fmt else "%Y-%m-%d")
                df[column] = parsed
    return df


tables = {name: read_table(name) for name in _CSV_SETTINGS}
"""
