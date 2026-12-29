"""Use one short schema-linking call for a bounded set of regression problems.

The model sees only the requested predictors and eligible dictionary entries.
The label, query, filters and sklearn operations come from the task, never
from model-supplied code. An unsupported request or reply returns None.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from .bindings import IDENTIFIER, column_messages, matches as _matches, parse_columns, words as _words


@dataclass
class FitRequest:
    labels: list[str]
    schema: dict[str, str]
    lines: list[str]

    @property
    def messages(self):
        return column_messages(self.labels, self.schema)

    def program(self, reply: str) -> str | None:
        """Only interpolate validated identifiers as Python string literals."""
        features = parse_columns(reply, self.schema, len(self.labels))
        if features is None:
            return None
        for label, key in zip(self.labels, features):
            matches = _matches(label, self.schema)
            if matches and key not in matches:
                return None
        return "\n".join([f"features = {features!r}", *self.lines])


def _filter(frame, clause, columns):
    """Recognize an entire condition or abstain, never silently drop one."""
    if not clause:
        return []
    year = re.fullmatch(r"with (?:an? )?([\w ]*\byear\b[\w ]*) of (\d{4}) or (earlier|later)", clause, re.I)
    category = re.fullmatch(r"""(?:whose|where) ([\w ]+) is ['"]([^'"]+)['"]""", clause, re.I)
    if year:
        matches = _matches(year[1], {k: v for k, v in columns.items() if "year" in _words(v)})
        op = "<=" if year[3].lower() == "earlier" else ">="
        value = int(year[2])
    elif category:
        matches = _matches(category[1], columns)
        op, value = "==", category[2]
    else:
        return None
    if len(matches) != 1:
        return None
    return [f"{frame} = {frame}[{frame}[{matches[0]!r}] {op} {value!r}]"]


def _answer(question, labels, columns, logistic):
    """Return fixed operations for supported statistics and test predictions."""
    coef = re.fullmatch(r"what is the coefficient of (.+?)(?: \(.*\))?", question, re.I)
    if coef:
        indices = [i for i, label in enumerate(labels) if _words(label) == _words(coef[1])]
        if len(indices) == 1:
            return [f"RESULT = model.coef_.ravel()[{indices[0]}]"]
        return None
    if re.fullmatch(r"what is the intercept(?: of the (?:fitted )?model)?", question, re.I):
        return ["RESULT = model.intercept_[0]" if logistic else "RESULT = model.intercept_"]
    score = r"what is the (?:R²|R\^?2) (?:of the fit )?on the training (?:rows|data)(?: it used)?"
    if not logistic and re.fullmatch(score, question, re.I):
        return ["RESULT = model.score(train[features], y)"]

    if logistic and "probability" not in question.lower():
        return None
    lines = ["test = tables['test.csv']"]
    single = re.fullmatch(
        r"what is the predicted .+? for [\w ]+ (\d+) (?:of|in|from) test\.csv", question, re.I)
    mean = re.fullmatch(
        r"what is the (?:mean|average) predicted .+? (?:over|for) .*?test\.csv(.*)", question, re.I)
    count = re.fullmatch(
        r"how many [\w ]+ test\.csv(.*?) have a predicted probability .*? at least (\d+(?:\.\d+)?)",
        question, re.I)
    if single:
        ids = [k for k, desc in columns.items() if IDENTIFIER.search(desc)]
        if len(ids) != 1:
            return None
        lines += [f"test = test[test[{ids[0]!r}] == {int(single[1])}]",
                  "if len(test) != 1: raise ValueError('Ambiguous test row')"]
        expression = "prediction[0]"
    elif mean or (logistic and count and 0 <= float(count[2]) <= 1):
        conditions = _filter("test", (mean or count)[1].strip(), columns)
        if conditions is None:
            return None
        lines.extend(conditions)
        expression = "prediction.mean()" if mean else f"(prediction >= {float(count[2])!r}).sum()"
    else:
        return None
    prediction = ("model.predict_proba(test[features])[:, 1]" if logistic
                  else "model.predict(test[features])")
    return [*lines, f"prediction = {prediction}", f"RESULT = {expression}"]


def make_fit_request(objective: str, file_paths: list[str], csv_settings: dict) -> FitRequest | None:
    """Require a single train-only target and ordinary regression with intercept."""
    paths = {Path(p).name: Path(p) for p in file_paths}
    if not {"train.csv", "test.csv", "data_dictionary.csv"} <= paths.keys() & csv_settings.keys():
        return None
    text = " ".join(objective.split())
    fit = re.search(
        r"\bfit (?:an? )?(?:(?:ordinary )?least[- ]squares |OLS )?"
        r"(linear|logistic) regression ([^.;?]+?) on ([^.;?]+?),? using [\w ]*train\.csv([^.;?]*)",
        text, re.I,
    )
    questions = re.findall(r"\b((?:what is|how many) [^?]+)\?", text, re.I)
    if not fit or len(questions) != 1:
        return None
    logistic = fit[1].lower() == "logistic"
    options = r"without regulari[zs]ation,? " if logistic else ""
    outcome = re.fullmatch(options + r"with an intercept,? of (.+)", fit[2], re.I)
    action = r"(?:use|include|consider|train|keep|retain|fit)"
    if not outcome or re.search(
        rf"\b(?:only {action}|{action} only|restrict\w*|except|exclud\w+|filter\w*|discard|omit)\b",
        text, re.I,
    ):
        return None
    labels = re.split(r",\s*(?:and )?| and ", re.sub(r"^the ", "", fit[3], flags=re.I), flags=re.I)
    train = csv_settings["train.csv"]["na_values"].keys()
    test = csv_settings["test.csv"]["na_values"].keys()
    if len(train - test) != 1:
        return None
    target, = train - test
    with paths["data_dictionary.csv"].open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, delimiter=csv_settings["data_dictionary.csv"]["sep"])
        schema = {r.get("column"): r.get("description") for r in rows
                  if r.get("file") == "train.csv" and r.get("column") in train}
    if not train <= schema.keys() or not all(schema.values()):
        return None
    columns = {key: schema[key] for key in train if key in test}
    # A missing test column alone is insufficient if the objective names a shared field.
    requested = _words(outcome[1].split("(")[0])
    if requested and any(requested == _words(desc) for desc in columns.values()):
        return None
    forbidden = re.findall(r"""do not use the column described as ['"]([^'"]+)['"]""", text, re.I)
    if re.search(r"\bdo not use\b", text, re.I) and not forbidden:
        return None
    for desc in forbidden:
        matches = [k for k, v in columns.items() if v.lower() == desc.lower()]
        if len(matches) != 1:
            return None
        del columns[matches[0]]
    conditions = _filter("train", fit[4].strip(), columns)
    answer = _answer(questions[0], labels, columns, logistic)
    if conditions is None or answer is None:
        return None
    lines = [
        "from sklearn.linear_model import LinearRegression, LogisticRegression",
        f"train = tables['train.csv'].dropna(subset=features + [{target!r}])",
        *conditions,
        f"y = train[{target!r}]",
    ]
    if logistic:
        mapping = re.findall(r"\b([A-Za-z]+)\s*=\s*([01])\b", fit[2])
        if mapping and len(mapping) == 2 and {n for _, n in mapping} == {"0", "1"}:
            encoding = {k: int(v) for k, v in mapping}
            lines.append(f"y = y.map({encoding!r})")
        elif not re.search(r"\(1\) versus [^()]+ \(0\)", fit[2], re.I):
            return None
        lines += [
            "if set(y) != {0, 1}: raise ValueError('Unexpected class labels')",
            "model = LogisticRegression(penalty=None, max_iter=1500, tol=1e-9)",
        ]
    else:
        lines.append("model = LinearRegression()")
    lines.extend(["model.fit(train[features], y)", *answer])
    decimals = re.search(r"\b(\d+) decimals?\b", text, re.I)
    if decimals:
        lines.append(f"RESULT = round(float(RESULT), {int(decimals[1])})")
    candidates = {key: desc for key, desc in columns.items() if not IDENTIFIER.search(desc)}
    return FitRequest(labels, candidates, lines) if len(candidates) >= len(labels) else None
