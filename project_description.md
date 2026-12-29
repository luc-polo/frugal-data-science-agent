# Detailed project description

The project is organised as a pipeline. `agent.py` coordinates `agent_core`; `dsh.py` provides model loading and Python execution. This document grows as each block is implemented.

## Block 0 — Orchestration

`Agent.solve(tasks)` first tries to answer recognised calculations directly. It then builds prompts and checks which table questions it can solve with a predefined pandas operation. The model selects columns for those questions and writes Python for the remaining tasks. The agent runs the programs and validates their results. If time permits, it asks the model to correct up to three failed programs once.

It keeps a safety margin within the 40-second limit and reserves time for execution. It returns one numeric answer per task in the original order, with `0.0` for failed or unfinished tasks.

### Deterministic calculation rules

[`solve_rule()`](agent_core/calculation_rules.py) solves common maths questions without asking the model to write Python. For example, “What is 15% of 80?” gives `15 × 80 / 100 = 12`.

1. For a task without files, regular expressions identify the operation and extract numbers, dates and any requested decimal precision.
2. The matching rule computes the answer using Python or the harness calculator. The rules cover arithmetic, statistics, dates, integer operations and combinations, compound interest, percentages, expected payouts, conditional probability, payroll, two-variable linear systems and unit conversions.
3. If the result is finite, the agent applies any requested rounding and stores the answer. If no rule matches, the calculation fails, or the task has files, the agent continues to the router.

With `--model-log`, direct answers record `stage="rules"`, the rule name and the numeric result. Their prompt and reply are empty because the model was skipped.

The payroll rule adds the one-off bonus once per employee. The conversion rule uses the rate given in the question and checks the direction using both units. The linear solver uses exact fractions and requires a unique solution. For a test result, the probability rule uses the base rate, detection rate and false-positive rate to compute the probability of the condition given that result. An impossible observation or a mismatch between the condition and the question sends the task to the model.

## Block 1 - Router

This is a small deterministic process implemented in `agent.py`.
By identifying keywords in the objective and checking for attached files, it applies the following rules:

1. A task without files is a calculation task.
2. A task with files that mentions fitting or regression is a fit task.
3. Every other task with files is a table task.

The function returns `"calc"`, `"fit"`, or `"table"`.

## Block 2 — Schema profiler

[`build_data_card(objective, file_paths)`](agent_core/profiler.py) inspects the objective and attached CSV files. It returns a data card and per-file CSV settings.

### Outputs

- **Data card.** `Agent.solve()` sends this summary to the prompt builder. It includes the data dictionary when available and each data file's name, dimensions, separator, decimal mark, column names, observed missing-value markers and up to three raw sample rows. It also tells the model when the helpers will remove duplicates or normalise join keys.
- **Per-file CSV settings.** `Agent.solve()` passes these settings to the executor. They tell `read_table()` in Block 5.1 how to parse each file and its dates, which values to treat as missing and whether to remove duplicates or normalise join keys.

### Methods used

1. **Separator detection.** The profiler runs `csv.Sniffer` on the first ten lines. If detection fails, it selects the candidate separator that appears most often in the header.
2. **Decimal mark detection.** Regular expressions identify decimal commas and points in values such as `12,50` and `12.50`.
3. **Missing-value detection.** The profiler checks cells for common placeholders. Common placeholders are detected by comparing cell values against a predefined list (?, -, missing, NA, N/A, null, none, etc.) The profiler also reads the objective for additional missing-value rules (regex only). It records a rule like “`-1` means missing rent” only if it finds exactly one rent column.
4. **Duplicate-removal instructions.** It consists in flagging instructions of removing all duplicate rows in the objective, for identified files. The profiler flags a file when the objective names it and asks to keep one copy of each row or count each row once (it only uses regex).
5. **Join-key checks.** The profiler uses regex to identify differences in ID formatting mentioned in the objective. It then checks whether every reformatted ID from one table appears in the other. If exactly one pair of columns passes the checks, we keep the rule.
6. **Date detection.** The profiler identifies which CSV columns contain dates or timestamps and determines their format so `read_table()` can interpret them correctly. It uses a regular expression to recognise patterns such as `2024-12-25` (year-month-day). For dates with slashes, the objective must specify whether the day or month comes first. The profiler records the format only if every non-missing value is valid in that format. It skips join keys.


## Block 3 — Prompt builder

`build_prompt(objective, route, data_card)` creates one compact LLM prompt, formatted as a conversation split between the `system` and `user` roles required by the model.

- The `system` content defines permanent rules: return executable Python code only, follow every objective instruction, and assign one finite numeric answer to `RESULT`. It also adds route-specific guidance: Python/SymPy/NumPy for `calc`, pandas for `table`, and pandas with scikit-learn for `fit`.
- The `user` content contains the task objective. For `table` and `fit` tasks, it also includes the data card produced by the schema profiler.

It returns two message dictionaries ready for `dsh.LLM.chat()`.

## Block 4 — LLM generation

`generate_programs(conversations, max_time)` sends the conversations that still need Python code to `dsh.LLM.chat()`.

- We load the model selected in `config.py` once, when `Agent` is created.
- We generate replies in batches at temperature zero, with a configured token limit per reply and a shared time budget for the model call.

The function returns one reply per conversation in the original order. These replies provide the code for the executor.

### Block 4.1 — Table operations and column selection

Only tasks routed to `table` enter this step. Calculations and regression tasks keep their original prompts.

1. **Identify the operation.** [`make_table_request()`](agent_core/table_planning.py) uses regular expressions to recognise filters, grouped summaries, joins, statistics and derived values. For example, “What is the 75th percentile of the power output over all turbines?” gives the operation `quantile(0.75)` and the field “power output”.
2. **Select the columns.** One extra model call groups the recognised questions in the batch. For each question, Qwen receives the requested fields and the column names with their descriptions. It returns an ordered JSON list such as `["P"]`. The planner checks the number of columns, their names and their suitability for the operation before building the pandas program. The call allows up to 80 new tokens per reply and uses the same generation budget as Block 4.
3. **Handle other questions.** If the operation is unsupported or the column selection fails, [`ready_frame()`](agent_core/table_planning.py) prepares a shorter prompt showing how to access the columns in `df`. The agent adds the code that creates `df` from a single table or a join checked by the profiler. If it cannot prepare this DataFrame, it uses the full prompt from Block 3.

Both paths use the same executor and numeric validator. A retry includes the original data card and the complete failed program, including any code that prepared `df`.

With `--model-log`, `plan_messages` and `plan_reply` record the column selection. The log records `plan="table"` when the planner builds the program and `compact_messages` when the shorter prompt is used. In both cases, `reply` contains the program sent to the executor.

## Block 5 — Executor

`Agent.solve()` uses a `ThreadPoolExecutor` to run up to `MAX_WORKERS` programs at a time, with three workers by default.

[`execute_program()`](agent_core/executor.py) uses `_recover_code()` to extract Python from the model's reply. If the program lacks a `RESULT` assignment and ends with a simple `print(value)`, it rewrites that line as `RESULT = value`. For tasks with files, the executor places the CSV helpers before the recovered code.

`dsh.run_python()` runs the program in a fresh Python subprocess with the task files available by filename. It returns an `ExecResult` containing the value of `RESULT` or an error message, along with captured output and execution time. Block 6 validates this result.

### Block 5.1 — Schema-aware CSV helpers

[`build_csv_helpers(csv_settings, code)`](agent_core/csv_helpers.py) supplies the subprocess with `read_table()` and the settings from Block 2. Before the model's code runs, `read_table()` loads each CSV into a pandas DataFrame. The generated program accesses these DataFrames by filename through the `tables` dictionary.

1. **CSV parsing and missing values.** `read_table()` passes the separator, decimal mark and missing-value markers to `pandas.read_csv()`. This lets pandas treat `-1` as missing in a distance column while preserving a valid temperature of `-1`.
2. **Duplicate removal.** For files flagged by the profiler, the helper keeps one copy of each exact row. Rows that share an ID but differ in another column remain separate.
3. **Join-key normalisation.** The helper reads both identified keys as strings and applies the rule selected by the profiler. It uppercases one key or removes a specified prefix and, if requested, leading zeros. The generated program performs the join.
4. **Automatic numeric conversion.** The helper uses regular expressions to separate numbers from units in text columns, skipping identified join keys. It converts a column only when every non-missing value parses and all values use the same unit or have no unit. Percentages stay in percentage points, so `12%` becomes `12.0`.

   For example, in development task `d_032`, the model sees `160 km` in the raw sample from `deliveries.csv`. The generated program reads `160.0` from the first row of `tables["deliveries.csv"]["route"]`. The original CSV stays unchanged.

5. **Automatic datetime conversion with exceptions per column.**<a name="automatic-datetime-conversion-with-exceptions-per-column"></a>
    1. The profiler identifies valid date columns.
    2. After LLM code generation, inspect how each date column is used.
    3. Apply the following rules inside read_table()..

   | Generated code | How `read_table()` loads `25/12/2024` |
   | --- | --- |
   | `df['date'].str[:4]` or `df['date'].str[0:4]` | ISO string `"2024-12-25"` so the slice returns `"2024"` |
   | `df['date'].str.contains(...)`, another string operation or `datetime.strptime(...)` | Original string `"25/12/2024"` |
   | Everything else, including `df['date'].dt.year` | pandas datetime |

   For example, one program can filter delivery dates with `.str.contains('11/2022')` and group shipment dates by `.dt.year`. The delivery dates stay as text and the shipment dates become datetimes. If the same column needs both a year slice and another string operation, the original text takes priority.

## Block 6 — Numeric validator

`validate_result(result)` checks the `ExecResult` returned by the executor.

- We check whether execution succeeded and raise an error with the executor's message if it failed.
- We use `dsh.to_number()` to convert `RESULT` to a finite number. Values such as lists, booleans, and `NaN` raise an error.

The function returns the validated number. An execution or validation error makes the program eligible for a retry. A valid answer, including `0.0`, is final.

### Block 6.1 — One retry with targeted feedback

1. **Select failed programs.** If at least 5 seconds of working time remain, `Agent.solve()` takes the first three programs that raised an error, in task order. Empty replies and tasks answered by calculation rules are skipped.
2. **Build the retry prompt.** [`build_retry_prompt()`](agent_core/prompts.py) keeps the original conversation and appends the recovered Python code as the assistant's reply. The next user message gives the failing line when available, a short exception and one hint based on the route and error. It asks for the complete corrected program in fewer than 12 lines, ending with a numeric `RESULT`.
3. **Generate and check the correction.** Qwen generates the corrections in one batch at temperature zero, with up to 256 new tokens per reply. The agent reserves 2.5 seconds on the same clock to run and validate the corrections. Blocks 5 and 6 use the original files and CSV settings. If the retry fails or runs out of time, the answer stays at `0.0`.

With `--model-log`, the original messages and reply stay in the log alongside `retry_messages` and `retry_reply`. A successful correction records `initial_error` and `result`. If the corrected program also fails, the log keeps both `error` and `retry_error`.

## Block 7 — Local evaluation

`evaluate_dev.py` shuffles `dev.json` with a fixed seed and splits it into 80% tuning and 20% holdout, keeping a similar mix of `calc`, `table`, and `fit` tasks.

The evaluator checks answers against their tolerances and reports accuracy by task type, failed task IDs, model load time, and batch times. With `--model-log`, it saves the prompts, replies and results in one timestamped JSON file.
