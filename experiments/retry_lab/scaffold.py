"""Fit retries with a schema-derived sklearn example. Only the LLM reply runs."""

import re


def _columns(schema):
    files = {}
    current = {}
    for line in schema.splitlines():
        table = re.match(r"""tables\[['"]([^'"]+)['"]\]""", line.strip())
        column = re.match(r"""\s*['"]([^'"]+)['"]\s*\([^)]+\)\s*=\s*(.*)""", line)
        if table:
            current = files.setdefault(table[1], {})
        elif column:
            current[column[1]] = column[2]
    return files.get("train.csv", {}), files.get("test.csv", {})


def _match(label, cols):
    """Prefer a unique description match, leaving ambiguous names to the model."""
    def words(text):
        text = text.lower().replace("occupancy", "people present")
        return set(re.findall(r"[a-z]+", text)) - {
            "a", "an", "the", "of", "for", "on", "in", "to", "number", "loan"
        }

    terms = words(label)
    scores = {name: len(words(desc) & terms) for name, desc in cols.items()}
    best = max(scores.values(), default=0)
    matches = [name for name, score in scores.items() if score == best]
    return matches[0] if best and len(matches) == 1 else None


def _filter(variable, clause, columns):
    year = re.search(r"year[^.?!]*?\b(\d{4}) or (earlier|later)", clause, re.I)
    category = re.search(r"""whose (.+?) is ['"]([^'"]+)['"]""", clause, re.I)
    if year and (key := _match("year", columns)):
        op = "<=" if year[2].lower() == "earlier" else ">="
        return [f"{variable} = {variable}[{variable}[{key!r}] {op} {year[1]}]"]
    if category and (key := _match(category[1], columns)):
        return [f"{variable} = {variable}[{variable}[{key!r}] == {category[2]!r}]"]
    return []


def _example(objective, schema):
    train, test = _columns(schema)
    targets = train.keys() - test.keys()
    request = re.search(r"regression .*? on (.*?), using .*?train\.csv([^.]*)", objective, re.I)
    if not request or len(targets) != 1:
        return ""
    target, = targets
    labels = re.split(r",\s*(?:and )?| and ", request[1], flags=re.I)
    features = [_match(label, test) for label in labels]
    if None in features or len(set(features)) != len(features):
        return ""

    logistic = "logistic" in objective.lower()
    model = "LogisticRegression" if logistic else "LinearRegression"
    options = "penalty=None, max_iter=1500, tol=1e-9" if logistic else ""
    y = f"d[{target!r}]"
    positive = re.search(r"\(([a-zA-Z]+)\s*=\s*1\b", objective)
    if logistic and positive:
        y += f".eq({positive[1]!r}).astype(int)"
    lines = [
        f"from sklearn.linear_model import {model}",
        f"x = {features!r}",
        f"d = tables['train.csv'].dropna(subset=x + [{target!r}])",
        *_filter("d", request[2], test),
        f"y = {y}",
        f"m = {model}({options}).fit(d[x], y)",
    ]
    question = objective[request.end():]
    coefficient = re.search(r"coefficient of (.+?)(?: \(|\?)", question, re.I)
    if coefficient and (key := _match(coefficient[1], {k: test[k] for k in features})):
        expression = f"m.coef_.ravel()[{features.index(key)}]"
    elif "intercept" in question.lower():
        expression = "m.intercept_[0]" if logistic else "m.intercept_"
    elif "R²" in question:
        expression = "m.score(d[x], y)"
    elif "test.csv" in question:
        lines.append("t = tables['test.csv']")
        lines.extend(_filter("t", question, test))
        row = re.search(r"\b(\d+) of test\.csv", question, re.I)
        if row:
            ids = [c for c, desc in test.items() if re.search(
                r"\bidentifier\b|^[\w ]+ number\b", desc, re.I)]
            if len(ids) != 1:
                return "\n".join(lines)
            lines.append(f"t = t[t[{ids[0]!r}] == {int(row[1])}]")
        lines.append("p = m.predict_proba(t[x])[:, 1]" if logistic else "p = m.predict(t[x])")
        threshold = re.search(r"at least (\d+(?:\.\d+)?)", question, re.I)
        if threshold and "how many" in question.lower():
            expression = f"int((p >= {threshold[1]}).sum())"
        elif "mean" in question.lower():
            expression = "p.mean()"
        elif row:
            expression = "p[0]"
        else:
            return "\n".join(lines)
    else:
        return "\n".join(lines)
    decimals = re.search(r"\b(\d+) decimal", question, re.I)
    if decimals:
        expression = f"round(float({expression}), {int(decimals[1])})"
    return "\n".join([*lines, f"RESULT = {expression}"])


def fit_prompt(objective: str, schema: str, error: str) -> list[dict]:
    example = _example(objective, schema)
    system = (
        "Return a complete short Python program only. tables is a dictionary of prepared "
        "pandas DataFrames. Units and missing values are already handled. "
        "Do not reload files. Assign one finite number to RESULT."
    )
    prompt = f"Earlier failure: {error.strip().splitlines()[-1][:160] if error.strip() else 'unknown'}"
    prompt += f"\n{schema}\n\n{objective}"
    if example:
        prompt += f"\n\nCheck this suggested solution against the objective. Keep correct lines, "
        prompt += f"complete any missing steps and return the full code.\n{example}"
    else:
        prompt += "\nUse sklearn.linear_model with an intercept and only the stated features. "
        prompt += "For logistic use penalty=None, max_iter=1500, tol=1e-9 and encode positive as 1."
    return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
