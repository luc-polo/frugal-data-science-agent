"""Schema-grounded program generation with reusable CSV operations."""

from __future__ import annotations

import csv
from itertools import islice
from pathlib import Path

from agent_core.config import PROGRAM_TIMEOUT_S
from agent_core.executor import _strip_code_fence
from agent_core.executor import execute_program as baseline_execute
from agent_core.profiler import _detect_decimal_format, _detect_separator
from agent_core.prompts import build_prompt as baseline_prompt
from dsh import ExecResult, run_python


TABLE_TOOLS = (
    "Available functions (already defined in the Python runner):\n"
    "- read_table('file.csv') returns a pandas DataFrame, sets the CSV separator and "
    "decimal mark automatically, and recognizes ordinary missing tokens.\n"
    "- num(df['column']) returns a numeric Series including for unit-suffixed values. "
    "It accepts decimal=',' and missing=-1 when specified. Missing values become NaN. "
    "Percent values stay in percentage points.\n"
)

TABLE_STEPS = (
    "Use the dictionary to select the exact physical columns for each file. "
    "Use num() on the columns used for numerical filters and computations. "
    "Apply the specified missing and deduplication rules to relevant columns. "
    "For joins, normalize key case as requested before merging on explicit columns. "
    "For dates, use pd.to_datetime with the stated date format. "
    "Apply filters before aggregation and round only the final answer."
)

FIT_STEPS = (
    "Use the dictionary to map features, target, filters and row identifiers "
    "to the exact physical columns. Select only the requested features in the same "
    "order for both files. Convert those columns with num() and drop missing rows "
    "only for the necessary columns. Apply any training-row filter before fitting. "
    "Use LinearRegression() for OLS with intercept or "
    "LogisticRegression(penalty=None, max_iter=1500, tol=1e-9) for unregularized "
    "logistic regression with intercept. Map the positive target to 1 and the "
    "negative target to 0 according to the objective. For requested probabilities "
    "or counts, use predict_proba(X)[:, 1]. Round only the final answer."
)


TABLE_PREAMBLE = r"""
def read_table(name, **options):
    import pandas as pd

    separator, decimal = _TABLE_FORMATS[name]
    defaults = dict(sep=separator, decimal=decimal, encoding="utf-8-sig",
                    na_values=["?", "-", "missing"])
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


def build_prompt(
    objective: str, route: str, data_card: str | None = None
) -> list[dict[str, str]]:
    """Give table and regression programs a small, task-independent toolbox."""
    if route == "calc":
        return baseline_prompt(objective, route, data_card)

    steps = FIT_STEPS if route == "fit" else TABLE_STEPS
    system = (
        "You solve one data-analysis objective by writing concise, executable Python. "
        "Return code only. Use the full attached files. The sample rows describe "
        "the format. Assign the final answer as one finite numeric scalar to RESULT.\n"
        f"{TABLE_TOOLS}\n{steps}"
    )
    user = f"OBJECTIVE:\n{objective}"
    if data_card:
        user += f"\n\n{data_card}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _table_formats(file_paths: list[str]) -> dict[str, tuple[str, str]]:
    """Gather the delimiter and decimal mark from a small sample of each file."""
    formats = {}
    for file_path in file_paths:
        path = Path(file_path)
        with path.open(encoding="utf-8-sig", newline="") as file:
            lines = list(islice(file, 32))
        separator = _detect_separator("".join(lines))
        cells = [
            cell.strip()
            for row in csv.reader(lines, delimiter=separator)
            for cell in row
        ]
        decimal = "," if _detect_decimal_format(cells) == "comma" else "."
        formats[path.name] = separator, decimal
    return formats


def execute_program(
    reply: str, file_paths: list[str], timeout_s: float = PROGRAM_TIMEOUT_S
) -> ExecResult:
    """Run generated code with the toolbox when the reply uses it."""
    code = _strip_code_fence(reply)
    if not file_paths or ("read_table" not in code and "num(" not in code):
        return baseline_execute(reply, file_paths, timeout_s=timeout_s)

    source = f"_TABLE_FORMATS = {_table_formats(file_paths)!r}\n{TABLE_PREAMBLE}\n{code}"
    return run_python(source, file_paths, timeout_s=timeout_s)


def configure() -> None:
    """Install the alternative prompt and executor in the active benchmark process."""
    import agent

    agent.build_prompt = build_prompt
    agent.execute_program = execute_program
