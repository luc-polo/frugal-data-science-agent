"""Rescore raw measurements and export paired comparisons without running the model."""
import csv
import json
from collections import Counter
from statistics import mean

from evaluate_dev import _is_correct, SOLVE_LIMIT_S
from .bench import HERE, RUNS, tasks

NAMES = {
    "first": "No retry",
    "old": "Original retry",
    "edit": "Targeted edit",
    "restart": "Schema restart",
    "example": "One worked example",
    "scaffold": "Regression draft in prompt",
    "hybrid": "Hybrid, up to three",
    "wide": "Hybrid, all failures",
    "guided": "Hybrid, one-line example",
}


def read(split, name):
    records = json.loads((RUNS / f"{split}-{name}.json").read_text())
    assert records["complete"] and records["split"] == split
    return records


def measure(split, name, first, data, labels):
    details = []
    times = []
    for before, after in zip(first["batches"], data["batches"], strict=True):
        attempts = after.get("attempts", [])
        batch = before["number"]
        assert batch == after["number"]
        if "tasks" in after:
            assert before["tasks"] == after["tasks"]
        by_id = {a["id"]: a for a in attempts}
        assert len(attempts) == len(by_id)
        failures = [r for r in before["tasks"] if r.get("error") and r.get("reply") and "result" not in r]
        eligible = failures if name in ("wide", "guided") else failures[:3]
        if name != "first":
            assert after["eligible"] == [r["id"] for r in eligible]
            assert set(by_id) <= set(after["eligible"])
        times.append(dict(split=split, variant=name, batch=batch, size=len(before["tasks"]),
                          first_s=round(before["first_s"], 4),
                          extra_s=round(after["total_s"] - before["first_s"], 4),
                          total_s=round(after["total_s"], 4),
                          timings="replay" if data.get("replay") else "live",
                          errors=len(failures), attempts=len(attempts),
                          over_limit=int(after["total_s"] > SOLVE_LIMIT_S)))
        for row in before["tasks"]:
            key = row["id"]
            task = labels[key]
            retry = by_id.get(key, {})
            valid = "result" in retry
            answer = retry["result"] if valid else row["answer"]
            initial = _is_correct(row["answer"], task)
            final = _is_correct(answer, task)
            assert initial == row["correct"]
            if valid:
                assert final == retry["correct"]
            details.append(dict(split=split, variant=name, batch=batch, task=key, type=task["type"],
                                first_valid=int("result" in row), first_correct=int(initial),
                                attempted=int(bool(retry)), method=retry.get("method", name if retry else ""),
                                model_retry=int(bool(retry.get("messages"))),
                                repeated=int(bool(retry.get("reply")) and retry["reply"] == row["reply"]),
                                repaired=int(valid), correct_repair=int(valid and final),
                                final_correct=int(final), change=int(final) - int(initial)))
    assert [r["task"] for r in details] == list(labels)
    total = sum(r["final_correct"] for r in details)
    all_times = [r["total_s"] for r in times]
    summary = dict(split=split, variant=name, correct=total, n=len(details),
                   pct=round(100 * total / len(details), 2),
                   gained=sum(r["change"] == 1 for r in details),
                   lost=sum(r["change"] == -1 for r in details),
                   **{k: sum(r[k] for r in details) for k in (
                       "attempted", "model_retry", "repeated", "repaired", "correct_repair")},
                   **{f: sum(r["final_correct"] for r in details if r["type"].startswith(f + "."))
                      for f in ("calc", "table", "fit")},
                   mean_s=round(mean(all_times), 3), max_s=round(max(all_times), 3),
                   extra_s=round(mean(r["extra_s"] for r in times), 3),
                   over_limit=sum(r["over_limit"] for r in times), timings=times[0]["timings"])
    return summary, times, details


def export(filename, records):
    directory = HERE if RUNS == HERE / "runs" else RUNS
    with (directory / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    summaries, timings, outcomes = [], [], []
    for split in ("train", "validation"):
        first = read(split, "first")
        labels = {t["id"]: t for t in tasks(split)}
        for name in NAMES:
            row, batches, details = measure(split, name, first, read(split, name), labels)
            summaries.append(row)
            timings.extend(batches)
            outcomes.extend(r for r in details if not r["first_valid"])
            print(split, name, row["correct"], row["mean_s"],
                  Counter((r["method"], r["correct_repair"]) for r in details if r["attempted"]))
    export("comparison.csv", summaries)
    export("batch_times.csv", timings)
    export("retry_outcomes.csv", outcomes)


if __name__ == "__main__":
    main()
