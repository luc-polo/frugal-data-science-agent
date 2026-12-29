"""Fresh wording check on synthetic data. Eight pairs with identical answers."""
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

from dsh import to_number
from .bench import MODEL_ID, RUNS, hashes, load_model
from .candidate import TableAgent
from .test_tables import DATES, fixtures

# Expected values are computed from the five turbines in the independent test fixture.
# Each pair varies the wording and keeps the task, files and position constant.
PAIRS = [
    ("What is the 75th percentile of the power output over all turbines?",
     "Find the upper quartile of recorded power output using linear interpolation.", 8.5),
    ("What is the population standard deviation of the power output over all turbines?",
     "Calculate the standard deviation of all recorded power measurements using divisor N.", sqrt(10)),
    ("How many turbines installed in 2023 are there?",
     "Count installations between January 1 and December 31, 2023 inclusive.", 4),
    ("Rank the region values by the mean power output, from highest (rank 1) to lowest. "
     "What is the rank of the North region?",
     "Order regions by decreasing average power. Which position does North occupy, starting at 1?", 3),
    ("Consider the number of days between the date installed and the delivery date. "
     "What is its average over the turbines?",
     "For turbines with both dates, average the elapsed days from installation to delivery.", 4),
    ("Among the turbines whose supplier is 'WindCo', what fraction (between 0 and 1) "
     "have a delivery date on or after April 3, 2023?",
     "Of WindCo turbines with a known delivery date, give the proportion delivered April 3, "
     "2023 or later as a number from 0 to 1.", 2 / 3),
    ("Compute the total power output for each region. Consider only the turbines with "
     "a delivery date in April 2023. What is the largest of these values?",
     "For April 2023 deliveries, sum power by region and return the highest regional total.", 8),
    ("Group the turbines by the rural status of their region and compute the mean power output "
     "per group. What is the smallest value?",
     "Compare average power by rural status using the region codes in the two files. "
     "Give the lower of the two means.", 14 / 3),
]


def run(compact=False):
    RUNS.mkdir(exist_ok=True)
    path = RUNS / ("wording-compact.json" if compact else "wording.json")
    if path.exists():
        raise FileExistsError(path)
    llm, info = load_model(MODEL_ID)
    if compact:
        from .compact import CompactAgent
        solver = CompactAgent(log_model_io=True, llm=llm)
    else:
        solver = TableAgent(log_model_io=True, llm=llm)
    report = dict(**info, sources=hashes("compact" if compact else "tables"), batches={})
    with TemporaryDirectory(dir=RUNS) as tmp:
        files = fixtures(Path(tmp))
        for index, name in enumerate(("standard", "reworded")):
            batch = []
            for i, pair in enumerate(PAIRS):
                joined = i == len(PAIRS) - 1
                suffix = " areas.csv writes the region key in lower case." if joined else ""
                batch.append(dict(id=str(i), files=files if joined else files[1:],
                                  objective=pair[index] + DATES + suffix))
            start = perf_counter()
            answers = solver.solve(batch)
            elapsed = perf_counter() - start
            rows = []
            for task, answer, log, pair in zip(batch, answers, solver.last_batch_log, PAIRS, strict=True):
                assert task["id"] == answer["id"] == log["id"]
                value = to_number(answer["answer"])
                rows.append(dict(answer=value, correct=abs(value - pair[-1]) <= 1e-6,
                                 planned="plan" in log))
            report["batches"][name] = dict(seconds=elapsed, rows=rows)
            print(name, sum(r["correct"] for r in rows), "of", len(rows), flush=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    run(parser.parse_args().compact)
