"""Alternative fallback for new wording. Give Qwen one already prepared DataFrame."""
import csv
import re
from pathlib import Path
from time import monotonic

from agent import Agent, _route_task
from agent_core.executor import _recover_code
from agent_core.profiler import build_data_card
from .candidate import TableAgent


def ready_frame(question, files):
    """Expose the actual physical keys and prepared dates. Refuse uncertain joins."""
    _, settings = build_data_card(question, files)
    dictionary = next((Path(p) for p in files if Path(p).name == "data_dictionary.csv"), None)
    if not dictionary:
        return None
    data = {n: v for n, v in settings.items() if n != dictionary.name}
    lines = ["import pandas as pd", "import numpy as np"]
    if len(data) == 1:
        name, = data
        lines.append(f"df = tables[{name!r}]")
    elif len(data) == 2 and all("join_key" in v for v in data.values()):
        left, right = data
        if data[left]["na_values"].keys() & data[right]["na_values"].keys():
            return None
        a, b = [v["join_key"]["column"] for v in data.values()]
        lines.append(f"df = tables[{left!r}].merge(tables[{right!r}], left_on={a!r}, right_on={b!r})")
    else:
        return None
    schema = []
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=settings[dictionary.name]["sep"]):
            name, key = row["file"], row["column"]
            if name in data and key in data[name]["na_values"]:
                is_date = key in data[name].get("date_formats", {})
                unit = row.get("unit")
                note = " [datetime, use .dt]" if is_date else f" [{unit}]" if unit else ""
                schema.append(f"df[{key!r}] = {row['description']}{note}")
    if not schema:
        return None
    # Strip standalone file-format statements handled by the shared loader.
    skip = re.compile(
        r"(?:missing values are (?:written|left empty)|dates (?:in |are )|"
        r"[^.]+\.csv uses |in [^.]+\.csv, columns are separated |"
        r"some [\w -]+ appear twice in |[^.]+\.csv contains duplicated? rows|"
        r"the [\w -]+ values carry their unit|you are given .+with a data dictionary\.|"
        r"[^.]+\.csv lists .+data_dictionary\.csv describes its columns\.|"
        r"the attached files describe [^.]+\.$)", re.I)
    parts = re.split(r"(?<=[.!?])\s+", question)
    query = " ".join(s for s in parts if "?" in s or not skip.match(s))
    prompt = [
        {"role": "system", "content": (
            "Write concise pandas code for the question. Return only executable Python. "
            "The complete cleaned data is already in df. pandas as pd and numpy as np are ready. "
            "Use the given column names exactly. Never load a file, redefine df with sample data, "
            "or invent columns. Missing values are NaN, numbers have units stripped, percentages "
            "are in points. Drop missing values only from columns needed for the computation. "
            "Apply the row filters before computing statistics. End with RESULT = one numeric scalar."
        )},
        {"role": "user", "content": (
            "Columns of df" + (" (already joined)" if len(data) == 2 else "") + "\n"
            + "\n".join(schema) + "\n\nQuestion\n" + query + "\n\nUse at most 8 lines. Code only."
        )},
    ]
    return prompt, "\n".join(lines) + "\n"


class CompactAgent(TableAgent):
    """Keep the table planner and replace only the table code-generation prompt."""

    def generate_programs(self, conversations, max_time=None):
        if not self._batch or max_time is None or max_time < 3:
            return super().generate_programs(conversations, max_time)
        end = monotonic() + max_time
        records = {id(log["messages"]): (t, log) for t, log in zip(self._batch, self.last_batch_log)}
        changes = {}
        for i, prompt in enumerate(conversations):
            task, log = records[id(prompt)]
            text, files = task["objective"], task["files"]
            if _route_task(text, files) != "table" or end - monotonic() < 3:
                continue
            try:
                view = ready_frame(text, files)
            except (OSError, KeyError, ValueError, csv.Error):
                continue
            if view:
                compact, prefix = view
                changes[i] = (prompt[:], prefix, log)
                prompt[:] = compact
        try:
            replies = self._generate(conversations, max(0, end - monotonic()))
        finally:
            # The root retry expects the full original context and the complete code.
            for i, (original, _, log) in changes.items():
                if "plan" not in log:
                    log["compact_messages"] = conversations[i][:]
                conversations[i][:] = original
        for i, (_, prefix, log) in changes.items():
            if "plan" not in log and i < len(replies) and replies[i].strip():
                replies[i] = prefix + _recover_code(replies[i])
        return replies

    def _generate(self, conversations, remaining):
        return super().generate_programs(conversations, remaining)


class PromptControl(CompactAgent):
    """Development ablation. Skip column planning to test the prompt on every table."""
    def _generate(self, conversations, remaining):
        return Agent.generate_programs(self, conversations, remaining)
