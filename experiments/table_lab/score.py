"""Audit scores and timings, counting table tasks only even in the mixed comparison."""
import json
from itertools import batched
from statistics import mean

from evaluate_dev import TASKS_PER_BATCH, _is_correct
from experiments.csv_lab.bench import RUNS as PREVIOUS, tasks
from .bench import RUNS, hashes


def check(path, expected, variant):
    run = json.loads(path.read_text())
    if run["sources"] != hashes(variant) or run["variant"] != variant:
        raise ValueError(f"{path.name} used a different solver or split")
    batches = run["batches"]
    rows = []
    for batch, saved in zip(batched(expected, TASKS_PER_BATCH), batches, strict=True):
        for task, row in zip(batch, saved["tasks"], strict=True):
            if (task["id"], task["type"]) != (row["id"], row["type"]):
                raise ValueError("Mismatched batch order")
            if _is_correct(row["answer"], task) != row["correct"]:
                raise ValueError("Score mismatch")
            if task["type"].startswith("table."):
                rows.append(row)
            elif "plan_messages" in row or "compact_messages" in row:
                raise ValueError("Extra call requested for a non-table task")
    times = [b["seconds"] for b in batches]
    timing = dict(load_seconds=round(run["load_seconds"], 3),
                  mean_seconds=round(mean(times), 3), max_seconds=round(max(times), 3),
                  batches=[round(t, 3) for t in times])
    return rows, timing, {k: run[k] for k in ("model", "revision", "device")}


def compare(split, layout, variant="tables"):
    data = tasks(split)
    if layout != "mixed":
        data = [t for t in data if t["type"].startswith("table.")]
    result = {}
    if layout != "shuffle":
        path = RUNS / f"{split}-{layout}-baseline.json"
        if layout == "mixed" and not path.exists():
            path = PREVIOUS / f"base-{split}.json"
        before, result["current"], control = check(path, data, "baseline")
    rows, result["experiment"], info = check(RUNS / f"{split}-{layout}-{variant}.json", data, variant)
    result.update(info)
    result["counts"] = {}
    for family in ["table", *sorted({r["type"] for r in rows})]:
        ids = [i for i, row in enumerate(rows) if family in ("table", row["type"])]
        counts = dict(tasks=len(ids), correct=sum(rows[i]["correct"] for i in ids),
                      accepted=sum("plan" in rows[i] for i in ids),
                      compact_prompts=sum("compact_messages" in rows[i] for i in ids),
                      direct_correct=sum("plan" in rows[i] and "result" in rows[i] and "retry_reply" not in rows[i]
                                         and rows[i]["correct"] for i in ids),
                      default_hits=sum("result" not in rows[i] and rows[i]["correct"] for i in ids))
        if layout != "shuffle":
            if info != control:
                raise ValueError("Model or device mismatch")
            counts.update(current=sum(before[i]["correct"] for i in ids),
                          gained=sum(rows[i]["correct"] and not before[i]["correct"] for i in ids),
                          lost=sum(before[i]["correct"] and not rows[i]["correct"] for i in ids))
        result["counts"][family] = counts
    return result


def wording(compact=False):
    from .wording import PAIRS
    data = json.loads((RUNS / ("wording-compact.json" if compact else "wording.json")).read_text())
    if data["sources"] != hashes("compact" if compact else "tables"):
        raise ValueError("Wording check used a different solver")
    results = {}
    for label, batch in data["batches"].items():
        rows = batch["rows"]
        for r, pair in zip(rows, PAIRS, strict=True):
            if (abs(r["answer"] - pair[-1]) <= 1e-6) != r["correct"]:
                raise ValueError("Wording score mismatch")
        results[label] = dict(correct=sum(r["correct"] for r in rows), tasks=len(rows),
                              accepted=sum(r["planned"] for r in rows), seconds=round(batch["seconds"], 3))
    return results


if __name__ == "__main__":
    report = dict(development=compare("train", "tables"), stress=compare("train", "shuffle"),
                  validation=compare("validation", "tables"), mixed=compare("validation", "mixed"),
                  wording=wording(), prompt_control=compare("train","tables","prompt"),
                  compact_wording=wording(True), sources=hashes("compact"))
    for split, layout in (("train", "tables"), ("train", "shuffle"),
                          ("validation", "tables"), ("validation", "mixed")):
        if (RUNS / f"{split}-{layout}-compact.json").is_file():
            report[f"compact_{split}_{layout}"] = compare(split, layout, "compact")
    print(json.dumps(report, indent=2))
