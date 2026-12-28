"""Hybrid retry. Complete known repairs locally and ask for short table calculations."""
import re

from agent import _route_task
from agent_core.executor import _recover_code
from .prompts import local_edit, restart, schema_card, start_table, summarize
from .scaffold import _example


def table_suffix(objective, schema, error):
    fields = "\n".join(line for line in schema.splitlines() if not line.startswith("tables["))
    return [
        {"role": "system", "content": (
            "Complete a Python notebook cell. A pandas DataFrame named df is ready. "
            "Return just 1-3 lines of Python ending with RESULT = a number. "
            "No comments or imports. Use df directly. Do not define df, read files or merge."
        )},
        {"role": "user", "content": (
            f"Previous error: {error}\n"
            "The files are already parsed, cleaned of missing markers and units, deduplicated and "
            "joined where requested. Use these exact df columns:\n"
            f"{fields}\n\n{objective}\n\n"
            "Filter rows with df.loc[condition, 'column'] before aggregation. "
            "For ratios, divide per row before taking statistics. "
            "Count recorded values with .count(). Round only the final scalar."
        )},
    ]


def guided_suffix(objective, schema, error):
    """Provide one analogous final calculation with invented columns and values."""
    text = objective.lower()
    if "rank" in text:
        question = "What rank is the west region (W) by average parcel weight, highest first?"
        line = "df.groupby('zone')['kg'].mean().rank(ascending=False).loc['W']"
    elif "group" in text or "per group" in text:
        question = "What is the smallest total weight by region?"
        line = "round(df.groupby('zone')['kg'].sum().min(), 1)"
    elif "how many" in text and "recorded" in text.split("?")[0]:
        question = "How many parcels have recorded weight?"
        line = "int(df['kg'].count())"
    elif "how many" in text:
        question = "How many parcels come from depots with capacity at least 500?"
        line = "int((df['cap'] >= 500).sum())"
    elif " per " in text or "divided by" in text:
        question = "What is the mean fee per kilogram across parcels?"
        line = "round((df['fee'] / df['kg']).mean(), 2)"
    else:
        question = "What is the mean weight of parcels from depots with capacity at least 500?"
        line = "round(df.loc[df['cap'] >= 500, 'kg'].mean(), 2)"
    fields = "\n".join(s for s in schema.splitlines() if s.startswith("  "))
    return [
        {"role": "system", "content": (
            "You write a single Python line in an existing notebook. The pandas DataFrame df "
            "is clean and already joined. Missing values are NaN. Reply only RESULT = expression."
        )},
        {"role": "user", "content": "df columns: kg weight, zone region, cap capacity, fee cost. " + question},
        {"role": "assistant", "content": "RESULT = " + line},
        {"role": "user", "content": f"Earlier error: {error}\n{objective}\n\n"
         f"Clean joined df columns:\n{fields}\nOne line of Python using df:"},
    ]


def plan(inp, log, settings, guided=False):
    objective, files = inp["objective"], inp["files"]
    route = _route_task(objective, files)
    error = summarize(log["error"])
    if route == "calc":
        if "probability" in objective.lower():
            return [
                {"role":"system", "content":"Write only short Python. Use built-in floats, no SymPy. "
                 "Assign the rounded numeric result to RESULT."},
                {"role":"user", "content":f"Earlier failure: {error}\n{objective}\n"
                 "For a positive test, apply Bayes' rule with prevalence p, sensitivity s "
                 "and false positive rate f: p*s / (p*s + (1-p)*f). Check the requested units."}
            ], "", "probability"
        if "not JSON serializable" in error and re.search(r"of type (?:Integer|Float|Rational) ", error):
            return None, _recover_code(log["reply"]) + "\nRESULT = float(RESULT)", "scalar"
        return local_edit(log, error, route), "", "edit"

    schema = schema_card(settings, files)
    if route == "fit":
        draft = _example(objective, schema)
        # Incomplete examples may omit a filter or the statistic. Avoid running fragments.
        filters = len(re.findall(r"\d{4} or (?:earlier|later)|whose .+? is ['\"]", objective, re.I))
        if ("\nRESULT = " in draft
                and draft.count("d = d[") + draft.count("t = t[") >= filters):
            return None, draft, "regression"
    else:
        prefix = start_table(settings)
        if prefix:
            if guided:
                return guided_suffix(objective, schema, error), prefix + "\n", "suffix"
            return table_suffix(objective, schema, error), prefix + "\n", "suffix"
    return restart(objective, route, schema, error, settings), "", "restart"
