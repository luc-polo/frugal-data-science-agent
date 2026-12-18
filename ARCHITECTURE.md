### Recommended architecture: hybrid compiler

The supplied [brief](</Users/Luc/Library/CloudStorage/OneDrive-Personal/Documents/Cours/MS2A/Machine Learning Practice/final project/ds_harness_instructions.html>) actually requires Python rather than Scala: the evaluator loads `agent.py` and provides Python-only tools. A Scala layer would add latency and deployment risk.

I recommend a small, five-module hybrid architecture:

- `agent.py` — orchestrates eight tasks, enforces the 40-second budget, batches inference, and isolates failures.
- `ingest.py` — detects CSV dialects, missing-value tokens and duplicates; reads the data dictionary and maps descriptions to actual column names.
- `planner.py` — uses batched `Qwen2.5-Coder-1.5B` inference only for semantic interpretation and unusual operations.
- `tools.py` — provides deterministic fast paths: SymPy for arithmetic, pandas for tables, and scikit-learn templates for linear/logistic regression. Generated code runs through `dsh.run_python`.
- `validate.py` — accepts only one finite scalar, applies requested rounding, and permits one focused repair before returning a numeric fallback.

```mermaid
flowchart LR
    T[8 tasks] --> A[Agent: router and timer]
    A --> I[Ingest and normalize]
    F[CSV files and dictionary] --> I

    I --> D{Known pattern?}
    D -->|Yes| X[Deterministic executor]
    D -->|No| L[Batched Coder LLM]
    L --> X

    X --> S[SymPy]
    X --> P[pandas]
    X --> M[scikit-learn]
    S --> V[Scalar validator]
    P --> V
    M --> V
    V -->|Valid| O[Numeric answers]
    V -->|Once only| L
```

This “deterministic-first, LLM-assisted” design should outperform a conversational ReAct agent: it avoids hallucinated calculations, never sends whole datasets to the model, uses all three CPU cores for execution, and reserves GPU time for the cases requiring language understanding.
