"""Paired live evaluation using the original mixed batches. Run with python -m."""
import argparse
import hashlib
import json
import os
import re
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import agent
import dsh
from agent_core.config import MODEL_ID
from evaluate_dev import TASKS_PER_BATCH, _is_correct, _prepare_task

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE / "runs"


def tasks(split):
    """Select only manifest records. There is deliberately no project holdout option."""
    manifest = (HERE / "split-manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != "4f6f113fcf0c9fa8a94161300ca64f40f095e3a521883885c4a4d8aefe14ffdf":
        raise ValueError("Expected the original experiment split from bdaff02")
    ids = json.loads(manifest)["ids"]
    train, validation = map(set, (ids["train"], ids["validation"]))
    if (len(train), len(validation)) != (108, 36) or train & validation:
        raise ValueError("Invalid split")
    if split not in ("train", "train-gpu", "validation") or not set(ids["train-gpu"]) <= train:
        raise ValueError("Invalid subset")
    wanted = ids[split]
    raw = (ROOT / "dev.json").read_text()
    decoder = json.JSONDecoder()
    selected = {m[1]: decoder.raw_decode(raw, m.start())[0]
                for m in re.finditer(r'\{\s*"id"\s*:\s*"([^"]+)"', raw) if m[1] in wanted}
    return [selected[k] for k in wanted]


def source_hashes(variant):
    sources = [ROOT / f for f in ("agent.py", "evaluate_dev.py", "dsh.py")]
    sources.extend(sorted((ROOT / "agent_core").glob("*.py")))
    sources.append(HERE / "split-manifest.json")
    if variant != "baseline":
        sources.extend(HERE / f for f in ("candidate.py", "fit.py", "table.py", "bindings.py"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def load_model(model_id):
    directory = os.getenv("DSH_INFERENCE_DIR")
    if directory:
        from .local_inference import FileInferenceClient, _private_directory
        model = FileInferenceClient(_private_directory(directory), model_id)
        return model, model.info
    start = perf_counter()
    model = dsh.load_llm(model_id)
    return model, dict(model=model_id, load_seconds=perf_counter() - start,
                       device=model.device, revision=dsh.cached_revision(model_id))


def run(split, variant, model_id, name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Use a simple run name")
    path = RUNS / f"{name}.json"
    RUNS.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    data = tasks(split)
    llm, info = load_model(model_id)
    if variant == "baseline":
        if model_id != MODEL_ID:
            raise ValueError("Baseline always uses the current model")
        # Only inject the already loaded model. Run the entire original solve().
        with patch.object(agent, "load_llm", return_value=llm):
            solver = agent.Agent(log_model_io=True)
    else:
        from .candidate import CsvAgent
        solver = CsvAgent(log_model_io=True, model_id=model_id, llm=llm, mode=variant)
    report = dict(split=split, variant=variant, **info, sources=source_hashes(variant), batches=[])
    print(variant, split, info, flush=True)
    for i, batch in enumerate(batched(data, TASKS_PER_BATCH), 1):
        with TemporaryDirectory(dir=RUNS) as tmp:
            inputs = [_prepare_task(t, Path(tmp) / str(j)) for j, t in enumerate(batch)]
            start = perf_counter()
            answers = solver.solve(inputs)
            seconds = perf_counter() - start
        logs = solver.last_batch_log
        assert [x["id"] for x in batch] == [x["id"] for x in answers] == [x["id"] for x in logs]
        for task, answer, log in zip(batch, answers, logs):
            value = dsh.to_number(answer["answer"])
            log.update(type=task["type"], answer=value, correct=_is_correct(value, task))
        report["batches"].append(dict(number=i, seconds=seconds, tasks=logs))
        report["complete"] = sum(len(b["tasks"]) for b in report["batches"]) == len(data)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(path)
        print(i, "correct", sum(r["correct"] for r in logs), "/", len(batch),
              "planned", sum("plan" in r for r in logs),
              "retries", sum("retry_reply" in r for r in logs), f"{seconds:.2f}s", flush=True)
    if source_hashes(variant) != report["sources"]:
        raise RuntimeError("The solver changed during this run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "train-gpu", "validation"])
    parser.add_argument("variant", choices=["baseline", "fit", "table", "both"])
    parser.add_argument("name")
    parser.add_argument("--model", default=MODEL_ID, choices=dsh.ALLOWED_MODELS)
    args = parser.parse_args()
    run(args.split, args.variant, args.model, args.name)
