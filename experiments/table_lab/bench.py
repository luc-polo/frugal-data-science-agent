"""Measure table accuracy in table-only batches or the original mixed batches."""
import argparse
import hashlib
import json
import random
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import agent
from agent_core.config import MODEL_ID
from dsh import to_number
from evaluate_dev import TASKS_PER_BATCH, _is_correct, _prepare_task
from experiments.csv_lab.bench import ROOT, load_model, source_hashes, tasks
from experiments.csv_lab.probe import shuffle_columns

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def hashes(variant):
    base = source_hashes("baseline")
    if variant != "baseline":
        paths = [HERE / name for name in ("planner.py", "conditions.py", "candidate.py")]
        if variant in ("prompt", "compact"):
            paths.append(HERE / "compact.py")
        paths.extend(HERE.parent / "csv_lab" / name for name in ("bindings.py", "table.py"))
        base.update({str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths})
    return base


def run(split, variant, layout):
    data = tasks(split)
    if layout != "mixed":
        data = [t for t in data if t["type"].startswith("table.")]
    if layout == "shuffle" and split != "train":
        raise ValueError("Stress tests are development-only")
    RUNS.mkdir(exist_ok=True)
    path = RUNS / f"{split}-{layout}-{variant}.json"
    if path.exists():
        raise FileExistsError(path)
    llm, info = load_model(MODEL_ID)
    if variant == "baseline":
        with patch.object(agent, "load_llm", return_value=llm):
            solver = agent.Agent(log_model_io=True)
    elif variant == "tables":
        from .candidate import TableAgent
        solver = TableAgent(log_model_io=True, llm=llm)
    else:
        from .compact import CompactAgent, PromptControl
        if variant == "prompt" and split != "train":
            raise ValueError("Prompt ablation is development-only")
        solver = (CompactAgent if variant == "compact" else PromptControl)(log_model_io=True, llm=llm)
    rng = random.Random(42)
    report = dict(split=split, variant=variant, layout=layout, **info, sources=hashes(variant), batches=[])
    for i, batch in enumerate(batched(data, TASKS_PER_BATCH), 1):
        with TemporaryDirectory(dir=RUNS) as tmp:
            inputs = [_prepare_task(t, Path(tmp) / str(j)) for j, t in enumerate(batch)]
            if layout == "shuffle":
                for item in inputs:
                    shuffle_columns(item["files"], rng)
            start = perf_counter()
            answers = solver.solve(inputs)
            seconds = perf_counter() - start
        logs = solver.last_batch_log
        for t, a, r in zip(batch, answers, logs, strict=True):
            assert t["id"] == a["id"] == r["id"]
            if not t["type"].startswith("table."):
                assert "plan_messages" not in r
            value = to_number(a["answer"])
            r.update(type=t["type"], answer=value, correct=_is_correct(value, t))
        report["batches"].append(dict(number=i, seconds=seconds, tasks=logs))
        summary = [r for r in logs if r["type"].startswith("table.")]
        print(i, "tables", sum(r["correct"] for r in summary), "/", len(summary),
              "planned", sum("plan" in r for r in summary), f"{seconds:.2f}s", flush=True)
    if hashes(variant) != report["sources"]:
        raise RuntimeError("The solver changed during this run")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "validation"))
    parser.add_argument("variant", choices=("baseline", "tables", "compact", "prompt"))
    parser.add_argument("--layout", choices=("tables", "mixed", "shuffle"), default="tables")
    args = parser.parse_args()
    run(args.split, args.variant, args.layout)
