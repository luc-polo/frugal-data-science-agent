# DS-Harness agent architecture

The [harness](ds_harness_instructions.html) sends up to eight tasks to `Agent.solve()` in [agent.py](agent.py). The agent solves recognised calculations directly and asks the model to write Python for the remaining tasks. It returns one numeric answer per task in input order.

```mermaid
flowchart TD
    D{"Can a rule solve this task without files?"} -->|Yes| A["Store answer"]
    D -->|No| R{"Route remaining task"}
    R -->|calc| P["Build prompt"]
    R -->|table or fit| S["Profile CSV files"]
    S -->|Data card| P
    P --> G["Generate Python in one batch"]
    G --> C["Recover code from each reply"]
    C --> X["Run each program in a subprocess"]
    S -->|Per-file settings| H["CSV helpers<br/>read_table()"]
    C -->|How the code uses each date column| H
    H -->|Preloaded tables| X
    X --> V{"Valid numeric RESULT?"}
    V -->|Yes| A
    V -->|No| B{"Eligible for one retry<br/>and enough time left?"}
    B -->|Yes| T["Ask Qwen to correct the program<br/>with targeted feedback"]
    T --> C
    B -->|No| F["Keep 0.0"]
```

## Routing and generation

[Calculation rules](agent_core/calculation_rules.py) run before routing. They extract values from the objective and return a finite answer rounded as requested. Tasks with files and unmatched calculations continue through the router.

The router selects `calc` for tasks without files. For tasks with files, it selects `fit` if the objective contains `regression` or `fit` followed by a space. The match ignores case. All other tasks with files use `table`.

[The prompt builder](agent_core/prompts.py) combines route-specific instructions with the objective and any data card. All three routes use Qwen2.5-Coder-1.5B-Instruct, loaded once per agent. Generation uses greedy decoding with a limit of 512 new tokens per initial reply. The generated program handles task-specific operations and rounding, then assigns its answer to `RESULT`.

## How CSV files reach the program

[The profiler](agent_core/profiler.py) produces two outputs. The **data card** gives the model the schema, raw dimensions, up to three sample rows per file, the data dictionary when available, and relevant cleaning instructions. The **CSV settings** go directly to the executor.

Inside each subprocess, [`read_table()`](agent_core/csv_helpers.py) uses the per-file settings to load each CSV into a pandas DataFrame. Generated code accesses a full table as `tables["sales.csv"]`.

| Operation | When it applies |
| --- | --- |
| CSV parsing | Each file uses its detected separator, decimal mark and missing-value markers. A column-specific marker applies only when the profiler identifies one matching column. |
| Duplicate removal | The helper drops exact duplicate rows when the objective explicitly names the file and requests counting each row once. |
| Join-key normalization | For two data files, exactly one column pair must match the requested transformation without merging distinct IDs. The helper keeps both keys as strings and uppercases one key or removes its prefix and, if requested, leading zeros. Generated code performs the join. |
| Numeric conversion | The helper converts a text column only when every nonmissing value parses with a consistent unit. It skips identified join keys. Percentages stay in percentage points, so `12%` becomes `12.0`. |
| [Date normalization](project_description.md#automatic-datetime-conversion-with-exceptions-per-column) | The helper converts verified date columns to pandas datetime by default. It supplies ISO text for a four-character year slice and preserves the original text for other string operations. |

## Execution and validation

[The executor](agent_core/executor.py) checks the reply and any fenced Python blocks for usable code. If a program lacks a `RESULT` assignment and ends with a simple `print(value)`, it rewrites that line as `RESULT = value`. Recovery uses the original reply without a second model call.

[The harness](dsh.py) runs each program in a fresh subprocess with its task files. [The validator](agent_core/validation.py) accepts a finite number or a plain numeric string. If generation fails, direct answers are preserved and unresolved tasks keep the default `0.0`.

## One retry with targeted feedback

When execution or validation fails, the agent selects up to three failed programs in input order. [The retry prompt](agent_core/prompts.py) adds the recovered code, the failing line when available, a short exception and one hint to the original conversation. Qwen returns a complete corrected program for each selected task. The executor reuses the original CSV settings and validates each new result once. Accepted answers, including zero, stay unchanged.

## Time budget

Within the 40-second limit, [the configuration](agent_core/config.py) sets a 3-second safety margin and reserves 12 seconds for execution and validation. This leaves up to 25 seconds for initial prompt preparation and generation together. Up to three workers run programs concurrently. Each program gets an 8-second timeout or the remaining working time, whichever is shorter.

The retry uses the same clock. It starts only with at least 5 seconds of working time left, allows up to 256 new tokens per reply and reserves 2.5 seconds for execution and validation.
