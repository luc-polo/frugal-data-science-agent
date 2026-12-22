"""Build compact prompts for routed data-science tasks."""

from __future__ import annotations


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
    "Available functions (already defined in the Python runner):\n"
    "- read_table('file.csv') returns a pandas DataFrame, sets the CSV separator and "
    "decimal mark automatically, and recognizes ordinary missing tokens.\n"
    "- num(df['column']) returns a numeric Series including for unit-suffixed values. "
    "It accepts decimal=',' and missing=-1 when specified. Missing values become NaN. "
    "Percent values stay in percentage points.\n\n"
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
