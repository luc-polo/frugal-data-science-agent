"""Recheck both live runs and the development probes. Emit a compact JSON report."""
import json
from itertools import batched
from statistics import mean

from evaluate_dev import TASKS_PER_BATCH, _is_correct
from .bench import RUNS, source_hashes, tasks


def read(name, variant):
    data = json.loads((RUNS / f"{name}.json").read_text())
    if data["sources"] != source_hashes(variant):
        raise ValueError(f"{name} used a different solver or split")
    return data


def paired(split):
    data = tasks(split)
    control = read("base-" + split, "baseline")
    candidate = read("experiment-" + split, "both")
    for key in ("model", "revision", "device"):
        assert control[key] == candidate[key]
    result = {}
    for key, run, variant in (("current", control, "baseline"), ("experiment", candidate, "both")):
        assert run["complete"] and run["split"] == split and run["variant"] == variant
        batches = run["batches"]
        elapsed = [b["seconds"] for b in batches]
        for batch, saved in zip(batched(data, TASKS_PER_BATCH), batches, strict=True):
            for task, row in zip(batch, saved["tasks"], strict=True):
                assert task["id"] == row["id"] and task["type"] == row["type"]
                assert _is_correct(row["answer"], task) == row["correct"]
        logs = [row for b in batches for row in b["tasks"]]
        result[key] = dict(default_zero_hits=sum(r["correct"] and "result" not in r for r in logs),
                           planning_errors=sum("plan_error" in r for r in logs),
                           generation_errors=sum("generation_error" in r for r in logs),
                           load_seconds=round(run["load_seconds"], 3),
                           mean_seconds=round(mean(elapsed), 3), max_seconds=round(max(elapsed), 3),
                           batch_seconds=[round(v, 3) for v in elapsed])
    before, after = ([r for b in run["batches"] for r in b["tasks"]] for run in (control, candidate))
    result["counts"] = {}
    groups = {"overall", "csv", "calc", "table", "fit"} | {r["type"] for r in after if not r["type"].startswith("calc")}
    for label in sorted(groups):
        pairs = [(a, b) for a, b in zip(before, after, strict=True)
                 if label in ("overall", b["type"], b["type"].split(".")[0])
                 or (label == "csv" and not b["type"].startswith("calc"))]
        result["counts"][label] = dict(
            tasks=len(pairs), current=sum(a["correct"] for a, _ in pairs),
            experiment=sum(b["correct"] for _, b in pairs),
            gains=sum(not a["correct"] and b["correct"] for a, b in pairs),
            losses=sum(a["correct"] and not b["correct"] for a, b in pairs),
            requested=sum("plan_messages" in b for _, b in pairs),
            accepted=sum("plan" in b for _, b in pairs),
            plan_correct=sum("plan" in b and "retry_reply" not in b and b["correct"] for _, b in pairs))
    return result


def probes():
    train = {t["id"]: t for t in tasks("train") if t["files"]}
    results = {}
    ids = None
    for name in ("aligned-literal", "aligned-small", "aligned-coder", "shuffled-coder"):
        run = read(name, "both")
        rows = run["rows"]
        if ids is None:
            ids = [r["id"] for r in rows]
        assert ids == [r["id"] for r in rows] and len(ids) == len(set(ids))
        for row in rows:
            task = train[row["id"]]
            assert task["type"] == row["type"] and _is_correct(row.get("value"), task) == row["correct"]
        result = {k: run[k] for k in ("model", "revision", "device", "load_seconds") if k in run}
        result["shuffled"] = run.get("shuffle", False)
        result["selection_seconds"] = round(sum(run["seconds"]), 3)
        for group in ("table", "fit"):
            subset = [r for r in rows if r["type"].startswith(group)]
            result[group] = dict(tasks=len(subset), accepted=sum(r["accepted"] for r in subset),
                                 correct=sum(r["correct"] for r in subset))
        results[name] = result
    return results


if __name__ == "__main__":
    info = read("base-train", "baseline")
    report = {key: info[key] for key in ("model", "revision", "device")}
    report.update(train=paired("train"), validation=paired("validation"),
                  development_probes=probes(), sources=source_hashes("both"))
    print(json.dumps(report, indent=2))
