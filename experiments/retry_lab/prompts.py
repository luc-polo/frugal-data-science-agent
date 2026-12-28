"""Alternative chat prompts. No label, task type, task ID or answer is used."""
import re

from agent import _route_task
from agent_core.csv_helpers import build_csv_helpers
from agent_core.executor import _recover_code
from dsh import run_python

# Inspect prepared data inside the same subprocess environment as generated code.
# Only this fixed probe runs here. It never evaluates the previous reply.
PROBE = """
import pandas as pd
def describe():
    lookup = {}
    if 'data_dictionary.csv' in tables:
        for row in tables['data_dictionary.csv'].fillna('').to_dict('records'):
            desc = str(row.get('description', ''))
            if row.get('unit'):
                desc += ' [' + str(row['unit']) + ']'
            lookup[row.get('file'), row.get('column')] = desc
    lines = []
    for name, df in tables.items():
        if name == 'data_dictionary.csv':
            continue
        lines.append(f'tables[{name!r}]')
        for col, values in df.items():
            label = lookup.get((name, col), '')
            line = f'  {col!r} ({values.dtype}) = {label}'
            if pd.api.types.is_string_dtype(values.dtype) and values.nunique() <= 8:
                line += ' values ' + repr(values.dropna().unique().tolist())[:120]
            lines.append(line)
    return '\\n'.join(lines)
RESULT = describe()
"""


def summarize(error):
    lines = error.strip().splitlines()
    # Long sklearn advice can obscure the original exception.
    evidence = next((line for line in reversed(lines)
                     if re.match(r"^(?:\w+\.)*\w*(?:Error|Exception):", line)), lines[-1])
    return evidence[:240]


def diagnose(error, route):
    if route == "fit":
        if "intercept" in error:
            return "Use LinearRegression() with no arguments. It already fits an intercept."
        if "KeyError" in error:
            return "The target is in train only. Never select the target or drop missing targets on test."
        return ("Use only requested numeric predictors. First filter the training frame, "
                "then dropna on features + [target] together. Keep the same rows for X and y.")
    if "KeyError" in error or "IndexingError" in error:
        return ("Check which table owns each column. Merge first using left_on and right_on, "
                "then filter and aggregate on the merged frame." if route == "table" else
                "Check key names before indexing.")
    if "non-finite" in error or "NaN" in error:
        return "Check for empty filters. Keep numbers as floats. Use dropna on required columns only."
    if "str accessor" in error:
        return "The column is already numeric. Use it directly without .str."
    if "plain number" in error:
        return "A list is invalid. Reduce to the single statistic requested."
    return "Check types and variable definitions before using them."


def local_edit(log, error, route):
    code = _recover_code(log["reply"])
    trace = re.findall(r'File "solution.py", line \d+[^\n]*\n\s*([^\n]+)', log["error"])
    location = f"Failing line: {trace[-1][:200]}\n" if trace else ""
    return [*log["messages"], {"role": "assistant", "content": code},
            {"role": "user", "content":
             f"{location}Exception: {error}\n{diagnose(error, route)}\n"
             "Fix the program. Preserve the requested filters, calculation and rounding. "
             "Return the entire corrected Python program in under 12 lines. "
             "No comments, Markdown or explanation. End with RESULT = one number."}]


def schema_card(settings, files):
    result = run_python(build_csv_helpers(settings) + "\n" + PROBE, files, timeout_s=3.0)
    if not result.ok:
        raise RuntimeError(result.error)
    return result.value


def start_table(settings):
    files = [f for f in settings if f != "data_dictionary.csv"]
    if len(files) == 1:
        return f"df = tables[{files[0]!r}]"
    if len(files) == 2 and all("join_key" in settings[f] for f in files):
        left, right = files
        a, b = [settings[f]["join_key"]["column"] for f in files]
        return (f"df = tables[{left!r}].merge(tables[{right!r}], "
                f"left_on={a!r}, right_on={b!r}, how='inner')")
    return ""


def restart(objective, route, schema, error, settings):
    system = ("Write concise executable Python only. No comments or Markdown. "
              "End with RESULT = one finite number. Keep within 12 lines. "
              "Use the existing pandas DataFrames in tables. All CSV parsing, units, "
              "missing markers, verified duplicate removal and join key normalization are done. "
              "Use numbers directly and use .dt for datetime columns. Do not read files.")
    hint = ""
    if route == "table":
        prefix = start_table(settings)
        if prefix:
            hint = f"Begin your solution with this exact line:\n{prefix}\nUse df for every operation.\n"
        hint += "Filter before aggregating. For a per-row ratio, divide the columns first. Round only at the end."
    if route == "fit":
        hint = ("Choose only the requested predictors. Apply training filters, "
                "dropna(subset=features+[target]) on train. Only train has the target. "
                "Use LinearRegression() or LogisticRegression(penalty=None,max_iter=1500,tol=1e-9) "
                "from sklearn.linear_model. For probabilities use predict_proba(X)[:,1]. "
                "Match row identifiers by column value.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"A previous approach failed ({error}). Solve afresh.\n"
             f"Available fields:\n{schema}\n\n{hint}\n\nQuestion:\n{objective}"}]


def make_prompt(variant, inp, log, settings):
    objective, files = inp["objective"], inp["files"]
    route = _route_task(objective, files)
    error = summarize(log["error"])
    if variant == "edit" or route == "calc":
        return local_edit(log, error, route)
    schema = schema_card(settings, files)
    if variant == "example":
        from .examples import example_prompt
        return example_prompt(objective, route, schema, error, start_table(settings))
    if variant == "scaffold" and route == "fit":
        from .scaffold import fit_prompt
        return fit_prompt(objective, schema, error)
    if variant in ("restart", "scaffold"):
        return restart(objective, route, schema, error, settings)
    raise ValueError(variant)
