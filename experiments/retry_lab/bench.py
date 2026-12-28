"""Measure the root agent read-only. Run from the project root using -m."""
import argparse
import hashlib
import json
import os
import re
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import agent
from agent_core import config
from dsh import cached_revision
from evaluate_dev import TASKS_PER_BATCH, _prepare_task, _is_correct
from experiments.local_inference import FileInferenceClient
from .sandbox_agent import SandboxAgent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = HERE / "runs"
if os.environ.get("DSH_RETRY_RUN"):
    label = os.environ["DSH_RETRY_RUN"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("Use a simple run name")
    RUNS = RUNS / label


def tasks(split):
    ids = json.loads((HERE / "split-manifest.json").read_text())["ids"]
    assert split in ("train", "validation")
    assert len(set(ids["train"])) == 108 and len(set(ids["validation"])) == 36
    assert set(ids["validation"]).isdisjoint(ids["train"])
    wanted = ids[split]
    # Only decode the entries for this experiment, never the project holdout.
    raw = (ROOT / "dev.json").read_text()
    decoder = json.JSONDecoder()
    selected = {m[1]: decoder.raw_decode(raw, m.start())[0]
                for m in re.finditer(r'\{\s*"id"\s*:\s*"([^"]+)"', raw) if m[1] in wanted}
    return [selected[k] for k in wanted]


def hashes():
    paths = [ROOT / f for f in ("agent.py", "dsh.py", "evaluate_dev.py",
                              "experiments/experiment_retry.py", "submission/agent.py")]
    paths.extend(sorted((ROOT / "agent_core").glob("*.py")))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def model():
    directory = Path(os.environ["DSH_INFERENCE_DIR"])
    return FileInferenceClient(directory, config.MODEL_ID)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def first_pass(split, variant=None):
    assert Path(agent.__file__).resolve() == ROOT / "agent.py"
    instance = SandboxAgent(variant, llm=model())
    worker = json.loads((Path(os.environ["DSH_INFERENCE_DIR"]) / "ready.json").read_text())
    output = RUNS / f"{split}-{variant or 'first'}.json"
    RUNS.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    records = {"split": split, "variant": variant, "hashes": hashes(), "model": worker["model"],
               "device": "mps", "load_s": worker["load_seconds"],
               "revision": cached_revision(config.MODEL_ID), "batches": []}
    data = tasks(split)
    for i, batch in enumerate(batched(data, TASKS_PER_BATCH), 1):
        with TemporaryDirectory(prefix="dsh-retry-") as directory:
            inputs = [_prepare_task(t, Path(directory) / str(j)) for j, t in enumerate(batch)]
            start = perf_counter()
            final = instance.solve(inputs)
            total = perf_counter() - start
            elapsed = instance.first_s
            answers = instance.before
            repairs = instance.repairs
            logs = instance.last_batch_log
            assert [r["id"] for r in answers] == [r["id"] for r in logs] == [t["id"] for t in batch]
            if any(r["messages"] and r["reply"] is None for r in logs):
                raise RuntimeError("Missing worker response")
            valid = {r["id"]: r["result"] for r in repairs.get("attempts", []) if "result" in r}
            assert final == [dict(id=a["id"], answer=valid.get(a["id"], a["answer"])) for a in answers]
        for t, a, r in zip(batch, answers, logs):
            r.update(answer=a["answer"], correct=_is_correct(a["answer"], t), type=t["type"])
        for r in repairs.get("attempts", []):
            t = next(t for t in batch if t["id"] == r["id"])
            r["correct"] = "result" in r and _is_correct(r["result"], t)
        records["batches"].append(dict(number=i, first_s=elapsed, tasks=logs,
                                       total_s=total, **repairs))
        records["complete"] = sum(len(b["tasks"]) for b in records["batches"]) == len(data)
        save(output, records)
        print(i, "first", sum(r["correct"] for r in logs), "/", len(batch),
              "errors", sum("error" in r for r in logs), f"{elapsed:.2f}s",
              "total", f"{total:.2f}s", flush=True)
    assert records["hashes"] == hashes()
    if variant and not (RUNS / f"{split}-first.json").exists():
        # Persist an exact paired control for all other prompt replays.
        base = dict(records, variant=None, extracted_from=variant, batches=[])
        for b in records["batches"]:
            base["batches"].append(dict(number=b["number"], first_s=b["first_s"],
                                        total_s=b["first_s"], tasks=b["tasks"]))
        save(RUNS / f"{split}-first.json", base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "validation"])
    parser.add_argument("--variant")
    args = parser.parse_args()
    first_pass(args.split, args.variant)
