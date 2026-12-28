"""Replay real failures with their original remaining time, score after inference."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from evaluate_dev import _prepare_task, _is_correct
from .bench import RUNS, tasks, model, hashes, save
from .repair import retry


def replay(split, variant):
    first = json.loads((RUNS / f"{split}-first.json").read_text())
    assert first["complete"] and first["hashes"] == hashes()
    labels = {t["id"]: t for t in tasks(split)}
    llm = model()
    output = RUNS / f"{split}-{variant}.json"
    if output.exists():
        raise FileExistsError(output)
    result = {"split": split, "variant": variant, "batches": [], "replay": True}
    for b in first["batches"]:
        with TemporaryDirectory(prefix="dsh-retry-") as directory:
            inputs = [_prepare_task(labels[r["id"]], Path(directory) / str(i))
                      for i, r in enumerate(b["tasks"])]
            logs = [{k: r[k] for k in ("id", "messages", "reply", "error", "result") if k in r}
                    for r in b["tasks"]]
            start = perf_counter() - b["first_s"]
            meta = retry(variant, inputs, logs, llm, start)
            total = perf_counter() - start
        for a in meta["attempts"]:
            a["correct"] = "result" in a and _is_correct(a["result"], labels[a["id"]])
        result["batches"].append(dict(number=b["number"], total_s=total, **meta))
        result["complete"] = b["number"] == len(first["batches"])
        save(output, result)
        print(variant, b["number"], f"{total:.2f}s", " ".join(
            a["id"] + ("+" if a["correct"] else "x" if "result" in a else "-")
            for a in meta["attempts"]), flush=True)
    assert first["hashes"] == hashes()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["train", "validation"])
    p.add_argument("variants", nargs="+")
    args = p.parse_args()
    for name in args.variants:
        replay(args.split, name)
