"""Load CSVs into pandas DataFrames before the generated program runs."""


def build_csv_helpers(csv_settings: dict) -> str:
    """Include this task's CSV settings in the runner's source code."""
    return f"_CSV_SETTINGS = {csv_settings!r}\n{_HELPERS}"


# The runner starts a fresh Python process, so it needs the helper's source.
_HELPERS = r"""
def read_table(name, **options):
    import pandas as pd

    defaults = dict(encoding="utf-8-sig", **_CSV_SETTINGS[name])
    defaults.update(options)
    deduplicate = defaults.pop("deduplicate", False)
    join = defaults.pop("join_key", {})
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
        if column == key:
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
    return df


tables = {name: read_table(name) for name in _CSV_SETTINGS}
"""
