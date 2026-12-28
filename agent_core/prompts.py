"""Build compact prompts for routed data-science tasks."""

from __future__ import annotations

import re


CALC_PROMPT = (
    "Write a short Python program that solves the objective.\n"
    "Return executable Python code only, without explanations or Markdown fences.\n"
    "Follow every detail stated in the objective, including any parsing, missing-value, "
    "deduplication, join, filter, leakage-exclusion, model, and rounding instructions.\n"
    "Assign the final answer as one finite numeric scalar to RESULT.\n"
    "Use standard Python, SymPy, or NumPy for calculations."
)

CSV_PROMPT = (
    "You solve one data-analysis objective by writing concise, executable Python. "
    "Return code only. Use the full attached files. The sample rows describe "
    "the format. Define RESULT as a single finite numeric scalar.\n"
    "The Python runner already defines tables, a dictionary of pandas DataFrames. "
    "Use df = tables['file.csv'] with the exact filename shown in the data card. "
    "Never redefine tables or call pd.read_csv(). Missing values are NaN. "
    "Columns with a consistent numeric unit are already converted to numbers. "
    "Percentages stay in percentage points.\n\n"
)

TABLE_STEPS = (
    "Use the dictionary to select the exact physical columns for each file. "
    "Apply the specified missing and deduplication rules to relevant columns. "
    "For joins, merge on explicit columns. Use keys marked as already normalized in the data card "
    "without changing them. Otherwise normalize the keys as requested. "
    "For dates, use pd.to_datetime with the stated date format. "
    "Apply filters before aggregation and round only the final answer."
)

FIT_STEPS = (
    "Use the dictionary to map features, target, filters and row identifiers "
    "to the exact physical columns. Select only the requested features in the same "
    "order for both files. Drop missing rows "
    "only for the necessary columns. Apply any training-row filter before fitting. "
    "Use LinearRegression() for OLS with intercept or "
    "LogisticRegression(penalty=None, max_iter=1500, tol=1e-9) for unregularized "
    "logistic regression with intercept. Map the positive target to 1 and the "
    "negative target to 0 according to the objective. For requested probabilities "
    "or counts, use predict_proba(X)[:, 1]. Round only the final answer."
)

SYSTEM_PROMPTS = {
    "calc": CALC_PROMPT,
    "table": CSV_PROMPT + TABLE_STEPS,
    "fit": CSV_PROMPT + FIT_STEPS,
}


def build_prompt(
    objective: str,
    route: str,
    data_card: str | None = None,
) -> list[dict[str, str]]:
    """Pair the route's instructions with the objective and any CSV data card."""
    if route not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown route: {route!r}")

    user_content = f"OBJECTIVE:\n{objective}"
    if route != "calc" and data_card:
        user_content += f"\n\n{data_card}"

    return [
        {"role": "system", "content": SYSTEM_PROMPTS[route]},
        {"role": "user", "content": user_content},
    ]


def _retry_hint(error: str, route: str) -> str:
    """Give the model one hint about the exception."""
    if route == "fit":
        if "intercept" in error:
            return "Use LinearRegression() with no arguments. It already fits an intercept."
        if "KeyError" in error:
            return "The target is in train only. Never select the target or drop missing targets on test."
        return (
            "Use only requested numeric predictors. First filter the training frame, "
            "then dropna on features + [target] together. Keep the same rows for X and y."
        )
    if "KeyError" in error or "IndexingError" in error:
        if route == "table":
            return (
                "Check which table owns each column. Merge first using left_on and right_on, "
                "then filter and aggregate on the merged frame."
            )
        return "Check key names before indexing."
    if "non-finite" in error or "NaN" in error:
        return "Check for empty filters. Keep numbers as floats. Use dropna on required columns only."
    if "str accessor" in error:
        return "The column is already numeric. Use it directly without .str."
    if "plain number" in error:
        return "A list is invalid. Reduce to the single statistic requested."
    return "Check types and variable definitions before using them."


def build_retry_prompt(messages: list[dict], code: str, error: str, route: str) -> list[dict]:
    """Append the recovered program and targeted execution feedback to the original prompt."""
    lines = error.strip().splitlines()
    exception = next(
        (line for line in reversed(lines) if re.match(r"^(?:\w+\.)*\w*(?:Error|Exception):", line)),
        lines[-1],
    )[:240]
    trace = re.findall(r'File "solution.py", line \d+[^\n]*\n\s*([^\n]+)', error)
    location = f"Failing line: {trace[-1][:200]}\n" if trace else ""
    instruction = (
        f"{location}Exception: {exception}\n{_retry_hint(exception, route)}\n"
        "Fix the program. Preserve the requested filters, calculation and rounding. "
        "Return the entire corrected Python program in under 12 lines. "
        "No comments, Markdown or explanation. End with RESULT = one number."
    )
    return [
        *messages,
        {"role": "assistant", "content": code},
        {"role": "user", "content": instruction},
    ]
