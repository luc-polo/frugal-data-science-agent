"""Benchmark an agent on a pre-separated training or training-validation sample."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from importlib import import_module
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluate_dev import (
    MODEL_LOAD_LIMIT_S,
    SOLVE_LIMIT_S,
    TASKS_PER_BATCH,
    _family,
    _is_correct,
    _prepare_task,
)


def _load_entry(entry: str):
    module, separator, attribute = entry.partition(":")
    if not separator or not module or not attribute:
        raise ValueError(f"Expected module:attribute, got {entry!r}")
    return getattr(import_module(module), attribute)


def _stage(record: dict | None) -> str:
    if record is None:
        return "missing_log"
    if "stage" in record:
        return record["stage"]
    if record.get("error") is not None:
        return "execution_or_validation_error"
    if "result" in record:
        return "completed"
    if not (record.get("reply") or "").strip():
        return "no_generated_program"
    return "unfinished_program"


def evaluate(tasks: list[dict], create_agent, *, output: Path, agent: str,
             variants: list[str], batch_size: int) -> dict:
    total_started = perf_counter()
    instance = create_agent(log_model_io=True)
    model_load = perf_counter() - total_started
    print(f"Model load {model_load:.2f}s (limit {MODEL_LOAD_LIMIT_S:g}s)", flush=True)

    report = {
        "agent": agent,
        "variants": variants,
        "planned_tasks": len(tasks),
        "model_load_s": model_load,
        "batches": [],
        "tasks": [],
    }
    correct = Counter()
    totals = Counter()
    stages = Counter()
    for batch_number, batch in enumerate(batched(tasks, batch_size), start=1):
        with TemporaryDirectory(prefix="dsh-benchmark-") as directory:
            inputs = [
                _prepare_task(task, Path(directory) / str(i))
                for i, task in enumerate(batch)
            ]
            started = perf_counter()
            replies = instance.solve(inputs)
            elapsed = perf_counter() - started

        answers = {reply["id"]: reply.get("answer") for reply in replies}
        logs = {record["id"]: record for record in instance.last_batch_log}
        batch_correct = 0
        for task in batch:
            task_id = task["id"]
            answer = answers.get(task_id)
            passed = _is_correct(answer, task)
            record = logs.get(task_id)
            stage = _stage(record)
            batch_correct += passed
            for group in dict.fromkeys(("overall", _family(task), task["type"])):
                totals[group] += 1
                correct[group] += passed
            stages[stage] += 1
            report["tasks"].append({
                "id": task_id,
                "type": task["type"],
                "answer": answer,
                "expected": task["answer"],
                "tolerance": task["tol"],
                "correct": passed,
                "batch": batch_number,
                "stage": stage,
                "error": (record or {}).get("error"),
                "reply": (record or {}).get("reply"),
            })

        report["batches"].append({
            "seconds": elapsed,
            "count": len(batch),
            "correct": batch_correct,
            "over_limit": elapsed > SOLVE_LIMIT_S,
        })
        report["accuracy"] = {
            group: {"correct": correct[group], "total": totals[group]}
            for group in sorted(totals)
        }
        report["stages"] = dict(stages)
        report["elapsed_s"] = perf_counter() - total_started
        report["complete"] = totals["overall"] == len(tasks)
        temporary_report = output.with_name(f".{output.name}.tmp")
        temporary_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary_report.replace(output)
        print(
            f"Batch {batch_number} {batch_correct}/{len(batch)} in {elapsed:.2f}s "
            f"(cumulative {correct['overall']}/{totals['overall']})",
            flush=True,
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True, help="Pre-separated train-only JSON in /tmp")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file for the benchmark report")
    parser.add_argument("--agent", default="agent:Agent", help="Agent class as module:class")
    parser.add_argument(
        "--variant", action="append", default=[], metavar="MODULE:FUNCTION",
        help="Optional zero-argument configuration hook, applied before loading the model",
    )
    parser.add_argument("--batch-size", type=int, choices=range(1, TASKS_PER_BATCH + 1), default=TASKS_PER_BATCH)
    args = parser.parse_args()

    input_path = args.tasks.resolve()
    if not input_path.is_relative_to(Path("/tmp").resolve()):
        parser.error("--tasks must be a pre-separated training JSON stored in /tmp")
    if args.output.exists():
        parser.error("--output must be a new file")
    tasks = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not tasks:
        parser.error("--tasks must contain a nonempty JSON task list")
    if len({task["id"] for task in tasks}) != len(tasks):
        parser.error("--tasks must contain unique task IDs")

    for variant in args.variant:
        _load_entry(variant)()
    evaluate(tasks, _load_entry(args.agent), output=args.output, agent=args.agent,
             variants=args.variant, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
