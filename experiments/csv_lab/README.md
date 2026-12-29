# CSV column selection experiment

**CSV validation improved from 13/24 (54.2%) to 19/24 (79.2%).** Five gains were regressions and one was a join. The experiment kept all previously correct validation answers. The separate 36-task project holdout remains unused.

## Live comparison

| Mixed-batch results | Current, development | Experiment, development | Current, validation | Experiment, validation |
| --- | ---: | ---: | ---: | ---: |
| Tables | 26/47 | 40/47 | 12/17 | 13/17 |
| Regressions | 1/21 | 20/21 | 1/7 | 6/7 |
| **All CSV tasks** | **27/68** | **60/68** | **13/24** | **19/24** |
| Calculations | 40/40 | 40/40 | 11/12 | 11/12 |
| All tasks | 67/108 | 100/108 | 24/36 | 30/36 |
| Mean batch time | 23.63 s | 7.87 s | 24.11 s | 16.21 s |
| Slowest batch | 32.87 s | 26.90 s | 34.85 s | 29.87 s |

Both agents used the same cached Qwen Coder weights on the Mac GPU. The model loaded in 5.29 seconds, excluded from batch time. Timings cover one live run of each configuration, with 14 development batches and five validation batches. All finished within the 40-second limit on this machine. The challenge GPU was not tested. See [results.json](results.json) for the batch timings, model revisions, source hashes and paired gains and losses.

Development had 34 gains and one loss. The loss followed a rejected logistic regression mapping and an incorrect fallback answer. We froze the solver before running validation once per configuration. Of 24 validation CSV tasks, the planner attempted 17 and returned 16 accepted programs, all correct. The original generation path solved three of the remaining eight. The misses were one logistic regression and one each in derived values, filtering, grouping and statistics. No correct answer came from a default zero.

The validation set was also used in earlier project experiments. It contains only seven fits. Similar wording and dictionaries recur across the development and validation sets, and unrecognized phrasing can cause a missed constraint or a fallback. Treat the improvement as preliminary. The private test and project holdout were excluded from model selection and scoring.

## Use the experiment

[CsvAgent](candidate.py) is an opt-in subclass of the current agent. It uses the same `solve(tasks)` interface, model loader, CSV helpers, calculation rules, executor, validator, retry cap and 40-second clock. The root agent and submission have no dependency on this directory. Run from the repository root with the existing Python 3.12 environment.

```python
from experiments.csv_lab.candidate import CsvAgent

solver = CsvAgent()  # Qwen2.5-Coder-1.5B-Instruct, table and fit experiments enabled
answers = solver.solve(tasks)
```

Set `mode="fit"` or `mode="table"` to try one route in isolation. The default is `mode="both"`. The optional `model_id` must be in `dsh.ALLOWED_MODELS` and applies to the whole experimental agent. Each instance loads one model. No fine-tuning or new dependencies are required. This local experiment imports the repository modules and has not been packaged for submission.

## How the extra call works

1. [Table operations](table.py) and [regressions](fit.py) identify supported operations and the names of the fields needed in the objective. For example, a conditional average needs a measure and a filter column.
2. One greedy chat call for the eligible tasks in a batch receives field labels and dictionary descriptions. It asks for the physical column names as a JSON list in order. It uses at most 80 new tokens, six seconds and one third of the remaining generation allowance. It shares the existing generation deadline with ordinary code generation.
3. [Column checks](bindings.py) reject malformed responses, unknown keys, duplicate selections and conflicts with dictionary matches. The code quotes validated column names as literals in short pandas or scikit-learn programs. The LLM supplies no Python in this step.
4. Supported operations include simple aggregates, missing counts, row-wise ratios, group summaries and filters on verified many-to-one joins. Regression requires a unique training-only target. Predictors exclude recognized identifiers and explicit exclusions. The program applies recognized training filters, removes missing values from required columns, and fits OLS or unregularized logistic regression with an intercept.
5. The original code generator handles unsupported requests, rejected mappings and planner failures. All programs go through the existing subprocess, numeric checks and targeted retry. A fallback can produce a different answer because its batch and remaining generation time change.

## Model choice on development tasks

The [probe](probe.py) executed the same programs with three different ways of choosing columns. The denominator is the 54 of 68 development CSV tasks that the parser supported. These scores exclude ordinary code generation and retries. A rejected selection counts as a miss.

| Column selection | Tables | Regression | Correct |
| --- | ---: | ---: | ---: |
| Unique best word overlap, no LLM | 28/33 | 16/21 | 44/54 |
| Qwen2.5-0.5B-Instruct | 6/33 | 8/21 | 14/54 |
| Qwen2.5-Coder-1.5B-Instruct | 33/33 | 20/21 | **53/54** |
| Qwen Coder with randomized column names and order | 31/33 | 16/21 | 47/54 |

The first regression prompt often returned descriptions or a literal header word. A shared prompt showing the schema as name–description pairs improved the response format. The final checks accept case differences only when a single column matches and exclude join keys as candidate lookup attributes. The smaller model frequently returned descriptive phrases. Qwen Coder was selected on development and retained for the live comparison.

In the stress test, temporary copies received random five-letter column names, shuffled physical columns and a reordered dictionary. Shared train and test keys stayed consistent. The objective, descriptions and expected values stayed the same. Seven plans were rejected and all 47 accepted plans scored correctly. This checks sensitivity to headers and ordering. The underlying data and questions are still from development.

## Reproduce

The [manifest](split-manifest.json) comes from `bdaff02:experiments/retry_lab/split-manifest.json`. The [benchmark](bench.py) verifies the manifest hash, uses the mixed batches in order, and passes only ID, objective and files to the solver. It uses the tolerance in `evaluate_dev._is_correct` after inference. Runs write to ignored `runs/` files and refuse to overwrite a run name. Use a fresh checkout for the commands below if these runs already exist.

```sh
.venv/bin/python -B -m unittest discover -s experiments/csv_lab -v
.venv/bin/python -B -m unittest discover -s tests -v
export HF_HUB_OFFLINE=1
.venv/bin/python -B -m experiments.csv_lab.probe aligned-literal --model literal
.venv/bin/python -B -m experiments.csv_lab.probe aligned-small --model Qwen/Qwen2.5-0.5B-Instruct
.venv/bin/python -B -m experiments.csv_lab.probe aligned-coder
.venv/bin/python -B -m experiments.csv_lab.probe shuffled-coder --shuffle
.venv/bin/python -B -m experiments.csv_lab.bench train baseline base-train
.venv/bin/python -B -m experiments.csv_lab.bench train both experiment-train
.venv/bin/python -B -m experiments.csv_lab.bench validation baseline base-validation
.venv/bin/python -B -m experiments.csv_lab.bench validation both experiment-validation
.venv/bin/python -B -m experiments.csv_lab.score
```

The commands assume the corresponding models are cached. Only the smaller model probe needs the 0.5B snapshot. With no `DSH_INFERENCE_DIR`, inference runs via the current harness directly. Model-generated fallback programs run in the harness subprocess. Use an isolated environment for these runs.

For the Mac measurements, a [local worker](local_inference.py) adapted from the earlier experiment had GPU access and the benchmark processes ran in the restricted environment. To use the worker, create a private directory in one terminal and start the worker from the repository root.

```sh
mkdir -p experiments/csv_lab/runs
worker=$(mktemp -d experiments/csv_lab/runs/gpu-XXXXXXXX)
echo "$worker"
.venv/bin/python -B -m experiments.csv_lab.local_inference --worker "$worker"
```

In the benchmark terminal, set `DSH_INFERENCE_DIR` to the printed directory. After the worker prints its ready message, run the matching model's commands. Stop it with `touch "$DSH_INFERENCE_DIR/stop"`. For the smaller model use another private directory and add `--model Qwen/Qwen2.5-0.5B-Instruct` to the worker command.
