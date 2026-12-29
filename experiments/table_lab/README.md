# Table accuracy experiment

**The combined version solved 15/17 validation tables (88.2%), up from 12/17 (70.6%), both in table-only batches and in the original mixed batches.** The gains came from one join, one derived calculation and one statistic. It kept the 12 previously correct answers. In the table-only run, a filter failed even after retry and a grouped summary returned an incorrect number that passed numeric validation.

Only `table.*` questions count toward these scores. The agent still accepts the same mixed batches as the project. Its extra LLM call and shorter fallback prompt apply exclusively to the table route. The regression and calculation routes use the current code, prompts, model and retry policy. They share the batch clock, so a change in batch composition can affect their outputs.

## What changed the score

| Validation type | Current agent | Planner with original fallback | Planner with compact fallback |
| --- | ---: | ---: | ---: |
| Derived values | 2/3 | 2/3 | 3/3 |
| Filters | 2/3 | 2/3 | 2/3 |
| Group summaries | 2/3 | 2/3 | 2/3 |
| Joins | 3/4 | 4/4 | 4/4 |
| Statistics | 3/4 | 3/4 | 4/4 |
| **All tables** | **12/17** | **13/17** | **15/17** |
| Mean batch time | 15.26 s | 10.99 s | 10.40 s |
| Slowest batch | 24.35 s | 18.18 s | 21.41 s |

These runs used the same 17 validation questions in batches of eight, eight and one. The column planner handled ten, all correct. The compact fallback solved five of the other seven. The original fallback solved three. All scores use the project's numerical tolerance. No default zeros counted as successes in these runs.

The original mixed validation batches produced the same table scores by type. Calculations stayed at 11/12 and regressions at 1/7. Mean mixed batch time went from 24.11 to 24.68 seconds. The slowest experimental batch took 34.86 seconds against a 40-second limit. The [audited results](results.json) include timings, counts, model revision and source hashes. The mixed control comes from the earlier run of the unchanged root agent on the same Mac, with the same model revision and task order.

## Running the experiment

From the repository root, use the existing virtual environment and the cached Qwen2.5-Coder-1.5B-Instruct model. The experiment imports the current agent, along with column checks and simple table operations from the earlier [CSV experiment](../csv_lab/README.md). Nothing in the current agent or submission imports this experiment.

```python
from experiments.table_lab.compact import CompactAgent

agent = CompactAgent()
answers = agent.solve(tasks)
```

[TableAgent](candidate.py) keeps the original fallback prompt. [CompactAgent](compact.py) uses the same planner and a shorter fallback for tables. Both are local, opt-in variants.

## How the table path works

1. The [planner](planner.py) identifies supported operations and the roles of the required columns. This includes conditional percentages and fractions, percentiles, explicitly defined sample or population statistics, ranks, row-wise ratios, day differences and grouped summaries after a verified join. [Conditions](conditions.py) resolve comparisons, date boundaries and category codes from the dictionary.
2. One batched, greedy LLM call selects physical column names in the requested order. It has at most 80 new tokens and the smaller of six seconds or one third of the remaining generation time. The planner checks the returned JSON against the schema and the operation's requirements. A validated mapping selects columns for a short pandas program. No task IDs or reference answers enter this process.
3. When a question or mapping is unsupported, the compact fallback shows Qwen the question and column descriptions using the exact pandas indexing syntax. It supplies one prepared DataFrame, with verified dates and a join where the current profiler identified both keys. Uncertain joins keep the original prompt. The model generates the calculation. The current executor, numerical checks and targeted retry run within the original time limit.

## Generalization checks

The expanded planner covered all 47 development questions but only 10 of the 17 validation questions. The first version with the project's fallback solved 13/17 in validation. That matched the earlier CSV experiment's table score. A separate development test disabled column planning to measure the shorter prompt on every table, including the ones the planner could already solve. It increased accuracy from 25/47 to 32/47, with 11 gains and four losses. This prompted the test of the shorter prompt as a fallback.

- **New column names.** Both planner variants solved 47/47 original development tasks. The stress run uses temporary copies. Each physical column receives a random five-letter name. Column positions and dictionary rows are shuffled with seed 42. The questions, data and expected results remain fixed. The planner still solved 45 directly. The original fallback recovered neither remaining case, and the compact fallback recovered one for a total of 46/47.
- **New wording.** The [wording check](wording.py) runs eight synthetic turbine questions twice, with the same data and answers. Both agents solved 8/8 in the familiar form. For the reworded questions, the original fallback solved 0/8 and the compact fallback solved 5/8. This sample illustrates a real limitation of the rules. Conditions the parser does not understand can be skipped or misinterpreted.
- **Synthetic tests.** The tests exercise missing events in conditional proportions, date boundaries, undefined ratios, ranks, join direction, mixed-batch isolation, malformed mappings, retry context and the generation deadline.

The benchmark uses the fixed development and validation IDs from the existing public tuning pool, with numeric tolerance checked by `evaluate_dev._is_correct`. We used development tasks to implement the rules. The 17 validation questions were also used by earlier experiments. After the first validation result showed limited coverage, we tried the compact prompt and checked it on development and synthetic tasks before the second validation run. This makes the comparison exploratory. The separate 36-task project holdout and private test were excluded.

## Reproduction

Run from the root with a fresh `experiments/table_lab/runs/` directory. The [benchmark](bench.py) refuses to overwrite a run. Local logs include generated code and per-task outcomes. The [score check](score.py) rechecks task order, model revisions, solver file hashes, tolerances and route isolation. It accepts a new mixed baseline run, or uses the original mixed baseline from `experiments/csv_lab/runs/` when available. Timings are local Mac GPU measurements. They exclude loading the model and writing attachments. For the optional offline Mac inference worker, see the [CSV experiment instructions](../csv_lab/README.md#reproduce). Use an isolated environment for model-generated Python.

```sh
export HF_HUB_OFFLINE=1
.venv/bin/python -B -m unittest discover -s experiments/table_lab -v
.venv/bin/python -B -m experiments.table_lab.bench train baseline
.venv/bin/python -B -m experiments.table_lab.bench validation baseline
.venv/bin/python -B -m experiments.table_lab.bench validation baseline --layout mixed
.venv/bin/python -B -m experiments.table_lab.bench train prompt

for variant in tables compact
do
  .venv/bin/python -B -m experiments.table_lab.bench train "$variant"
  .venv/bin/python -B -m experiments.table_lab.bench train "$variant" --layout shuffle
  .venv/bin/python -B -m experiments.table_lab.bench validation "$variant"
  .venv/bin/python -B -m experiments.table_lab.bench validation "$variant" --layout mixed
done
.venv/bin/python -B -m experiments.table_lab.wording
.venv/bin/python -B -m experiments.table_lab.wording --compact
.venv/bin/python -B -m experiments.table_lab.score
```
