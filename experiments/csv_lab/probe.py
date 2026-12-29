"""Development only. Measure column selection and execution before any fallback."""
import argparse
import csv
import json
import random
import string
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from agent import _execute_answer, _route_task
from agent_core.config import LLM_BATCH_SIZE, MAX_WORKERS, MODEL_ID
from agent_core.profiler import build_data_card
from dsh import ALLOWED_MODELS, Clock
from evaluate_dev import TASKS_PER_BATCH, _is_correct, _prepare_task

from .bench import RUNS, load_model, source_hashes, tasks
from .bindings import literal
from .fit import make_fit_request
from .table import make_table_request


def shuffle_columns(files, rng):
    """Stress test on temporary copies. Preserve shared names across train and test."""
    data = [Path(f) for f in files if Path(f).name != "data_dictionary.csv"]
    dictionary = next(Path(f) for f in files if Path(f).name == "data_dictionary.csv")
    _, settings = build_data_card("", files)
    rename = {}
    for path in data:
        sep = settings[path.name]["sep"]
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header, *rows = csv.reader(stream, delimiter=sep)
        for key in header:
            if key not in rename:
                token = "".join(rng.choices(string.ascii_uppercase, k=5))
                while token in rename.values():
                    token = "".join(rng.choices(string.ascii_uppercase, k=5))
                rename[key] = token
        order = rng.sample(range(len(header)), len(header))
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter=sep)
            writer.writerow([rename[header[i]] for i in order])
            writer.writerows([row[i] for i in order] for row in rows if row)
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    idx = header.index("column")
    for row in rows:
        row[idx] = rename[row[idx]]
    rng.shuffle(rows)
    with dictionary.open("w", newline="") as stream:
        csv.writer(stream).writerows([header, *rows])


def execute(job):
    task, files, settings, request, reply = job
    program = request.program(reply)
    row = dict(id=task["id"], type=task["type"], reply=reply, accepted=bool(program), correct=False)
    if program:
        try:
            row["value"] = _execute_answer(program, files, Clock(), settings)
        except Exception as error:
            row["error"] = str(error)
        else:
            row["correct"] = _is_correct(row["value"], task)
    return row


def probe(model_id, name, shuffle=False):
    if not name.replace("-", "").isalnum():
        raise ValueError("Invalid run name")
    path = RUNS / f"{name}.json"
    RUNS.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    llm, info = load_model(model_id) if model_id != "literal" else (None, dict(model="literal"))
    rng = random.Random(42)
    report = dict(**info, sources=source_hashes("both"), shuffle=shuffle, rows=[], seconds=[])
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for batch in batched(tasks("train"), TASKS_PER_BATCH):
            with TemporaryDirectory(dir=RUNS) as tmp:
                requests = []
                for i, t in enumerate(batch):
                    item = _prepare_task(t, Path(tmp) / str(i))
                    files, question = item["files"], item["objective"]
                    if not files:
                        continue
                    if shuffle:
                        shuffle_columns(files, rng)
                    _, settings = build_data_card(question, files)
                    build = make_fit_request if _route_task(question, files) == "fit" else make_table_request
                    req = build(question, files, settings)
                    if req:
                        requests.append((t, files, settings, req))
                if not requests:
                    continue
                start = perf_counter()
                if llm:
                    replies = llm.chat([r.messages for *_, r in requests], max_new_tokens=80,
                                       temperature=0.0, thinking=False, batch_size=LLM_BATCH_SIZE, max_time=6.0)
                else:
                    replies = [literal(r) for *_, r in requests]
                report["seconds"].append(perf_counter() - start)
                jobs = [(*req, reply) for req, reply in zip(requests, replies, strict=True)]
                report["rows"].extend(pool.map(execute, jobs))
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for route in ["table", "fit"]:
        rows = [r for r in report["rows"] if r["type"].startswith(route)]
        print(route, len(rows), "eligible,", sum(r["accepted"] for r in rows), "accepted,",
              sum(r["correct"] for r in rows), "correct")
    print("Total selection time", sum(report["seconds"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--model", default=MODEL_ID, choices=["literal", *ALLOWED_MODELS])
    parser.add_argument("--shuffle", action="store_true", help="Rename and reorder development columns")
    args = parser.parse_args()
    probe(args.model, args.name, args.shuffle)
