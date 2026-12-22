# Recommended architecture

Use a hybrid architecture in which deterministic components route each task, inspect any attached files, and build a compact prompt. A single configured LLM generates Python code from that prompt. The agent runs the code to compute the answer, then validates the result.

Load `Qwen2.5-Coder-1.5B-Instruct` once. 
-A rule-based router uses file presence and regression phrases to select `calc`, `table`, or `fit`. 
-For tasks attaching files, a deterministic schema profiler creates a data card (a presentation of all attached files structure and content). 
This data card contains the raw `data_dictionary.csv`, each file's shape, separator, decimal format, column names, observed missing-value token, and the first two or three raw sample rows.
The profiler passes CSV settings directly to the executor. For example, `read_table()` can treat `-1` as missing in a distance column while preserving `-1` in a temperature column.

Batch all eight objectives and data cards into one GPU generation pass at temperature zero. Request only a short Python program producing one scalar. Execute it through `dsh.run_python`, with SymPy/NumPy for calculations, pandas for cleaning, filtering and joins, and scikit-learn for OLS or unregularized logistic regression. The LLM therefore interprets language; trusted libraries perform the arithmetic.

A final gate accepts only one finite number. *(Planned validation will also check integer, probability, and rounding requirements.)* Run execution across three CPU workers, isolate every task, maintain a deadline margin, and always return a numeric fallback. This five-module design is small, explainable, fast, and more general than templates or fine-tuning only 180 examples.

*(A planned repair pass will use the traceback and schema to retry syntax, runtime, or malformed-output failures in one batch.)*

```mermaid
flowchart LR
    T["8 tasks"] --> R{"Router"}
    R -->|calc| P["Prompt builder"]
    R -->|table or fit| I["Schema profiler<br/>"]
    I -->|one data card| P
    I -->|CSV settings for read_table| X
    P --> L["Qwen2.5-Coder 1.5B<br/>Batched, temperature 0"]
    L --> X["dsh.run_python<br/>(pandas, scikit-learn, ...)<br/>Maximum 3 workers"]
    X --> V{"Scalar validator"}
    V -->|valid| O["id + numeric answer"]
    V -.->|"one repair (planned)"| P
    V -->|deadline| F["Numeric fallback"]
    F --> O
```
