"""Supply read_table() and num() to generated Python programs."""


def build_csv_helpers(csv_settings: dict) -> str:
    """Include this task's CSV settings in the runner's source code."""
    return f"_CSV_SETTINGS = {csv_settings!r}\n{_HELPERS}"


# The runner starts a fresh Python process, so it needs the source of both functions.
_HELPERS = r"""
def read_table(name, **options):
    import pandas as pd

    defaults = dict(encoding="utf-8-sig", **_CSV_SETTINGS[name])
    defaults.update(options)
    return pd.read_csv(name, **defaults)


def num(values, decimal=None, missing=None, thousands=None):
    import pandas as pd

    if pd.api.types.is_numeric_dtype(values):
        result = pd.to_numeric(values, errors="coerce")
    else:
        text = (
            values.astype("string")
            .str.strip()
            .str.replace("−", "-", regex=False)
            .str.replace(r"(?<=\d)[ \u00a0\u202f]+(?=\d)", "", regex=True)
            .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
            .str.replace(r"^([+-]?)\s*[$€£¥]\s*", r"\1", regex=True)
        )
        numbers = text.str.extract(
            r"^([+-]?(?:\d[\d.,]*|[.,]\d+)(?:[eE][+-]?\d+)?)"
            r"\s*(?:[%$€£¥]|[A-Za-zµμ°][A-Za-z\d%€£µμ°/^.\-²³ ]*)?$",
            expand=False,
        )
        if thousands is not None:
            numbers = numbers.str.replace(thousands, "", regex=False)
        if decimal is None:
            commas = numbers.str.contains(",", regex=False, na=False)
            points = numbers.str.contains(".", regex=False, na=False)
            decimal = "," if commas.sum() > points.sum() else "."
        if decimal == ",":
            numbers = numbers.str.replace(",", ".", regex=False)
        result = pd.to_numeric(numbers, errors="coerce")
    if missing is not None:
        result = result.mask(result == missing)
    return result.astype(float)
"""
