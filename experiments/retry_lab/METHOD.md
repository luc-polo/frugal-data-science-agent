# How the retry benchmark works

All changes are confined to this experiment. Run modules from the project root so Python imports the current agent, including its calculation rules and CSV helpers. Running a script from the older experiments directory can select a different agent.

## Data and scoring

The [split manifest](split-manifest.json) preserves the existing order from the project's previous sandbox runs. It contains 108 development IDs and 36 experiment validation IDs from the 144-task tuning pool. The benchmark decodes only the requested IDs from dev.json. The separate 36-task project holdout and private test are excluded.

The solver and prompt builders receive only the objective, file paths and first-pass model log. The scorer uses the answer and tolerance after inference. A retry can replace a fallback only after the current executor and validator produce a finite scalar. We score each final answer with the project's `_is_correct`, including any fallback of zero. We count a retry as correct only when the program actually produced a valid number within tolerance. The exported gains and losses use the first-pass score on that same task. A correct fallback can therefore count as a loss if replaced with a wrong number.

The first-pass model is the locally cached Qwen2.5-Coder-1.5B-Instruct at revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`. The current agent uses greedy decoding with 512 new tokens. Retry prompts use greedy decoding with up to 256 new tokens and a single generation call for the batch. The current agent runs generated Python in the harness subprocess. Retries reuse the same executor and rebuild CSV settings from the original objective and files, preserving deduplication, join keys and missing markers.

## Comparisons

| Variant | What changes on a retry |
| --- | --- |
| `first` | Preserve the current answers. |
| `old` | Use the original experimental prompt verbatim, with the full conversation, failed reply and tail of the error. |
| `edit` | Keep the conversation. Show the recovered program, failing line where available, a short exception and a specific editing hint. Ask for the full program in under 12 lines. |
| `restart` | For CSVs, remove the failed code and raw samples. Inspect prepared frames in a separate subprocess. Supply column names, data types, descriptions, units, low-cardinality text values, and a suggested first line for verified joins or single tables. Put the question last. For calculations use the edit prompt. |
| `example` | Give one hand-written example about parcel deliveries that demonstrates the relevant operation. Use the prepared schema and the actual question after the example. For calculations use the edit prompt. |
| `scaffold` | Start from the restart approach. For fits, build a candidate with feature names, training filters and sklearn steps. Ask Qwen to check and complete it. Only Qwen's returned program runs. This uses rules as well as prompting. |
| `hybrid` | Execute complete regression drafts directly. For a table, bind a prepared or joined DataFrame to `df` and ask for only the final 1–3 lines. Convert unsupported SymPy scalar results where possible. Give probability questions a formula hint. |
| `wide` | Use the hybrid strategy on all eligible failures in the batch, still only once per task. |
| `guided` | Use the same eligibility and local rules as `wide`. For table tasks, show one short example chosen by operation and request one Python expression using the prepared frame. |

A draft uses the difference between training and test columns to infer a unique target. It maps predictor labels from the objective to dictionary descriptions by keyword overlap. It recognizes common phrases for year and category filters, coefficients, intercepts, R², row IDs, means and threshold counts. An incomplete draft falls back to a model request in the hybrid. This parser can miss unfamiliar wording and cannot prove that a plausible match is correct.

The usual cap is the first three failures with generated replies in each batch. The agent has 40 seconds per batch, including a 3-second safety margin. We skip retries with under 5 usable seconds, reserve 2.5 seconds after generation and use up to three execution workers. All timings exclude loading the model and writing the task attachments. The schema probe, prompt construction, model generation and Python execution are included.

For replay, every variant gets the exact saved first-pass messages, outputs, errors, remaining time and batch order. Each retry performs real inference when required and runs the proposed program. A replay batch time adds the measured retry duration to the frozen first-pass time. Live rows time both stages in sequence. Single runs on a Mac GPU are sensitive to load, long replies and device temperature. These measurements do not establish platform latency or confidence intervals.

## Research behind the prompts

- [Chen et al., Teaching Large Language Models to Self-Debug, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2460396f2d0d421885997dd1612ac56b-Abstract-Conference.html) tested code explanation and feedback from execution. The edit prompt uses a short description of the failure to conserve tokens.
- [Olausson et al., Is Self-Repair a Silver Bullet for Code Generation?, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9ddc141bdbf9d1db510cefff56c586ad-Abstract-Conference.html) found that repair benefits vary with feedback quality and compute budget. This motivated the comparison with a fresh generation and the timing measurements.
- [Zhong et al., Debug like a Human](https://arxiv.org/abs/2402.16906) used execution state to localize problems. Here the probe describes the actual input frames, avoiding the token cost of an entire execution trace.
- [Yin et al., Natural Language to Code Generation in Interactive Data Science Notebooks, ACL 2023](https://aclanthology.org/2023.acl-long.9/) studied pandas code generation with notebook state and examples. The short table prompt gives the model a ready-to-use DataFrame.
- [Gao et al., PAL, ICML 2023](https://proceedings.mlr.press/v202/gao23f.html) delegate computation to a Python interpreter. In the hybrid, the harness runs complete regression drafts and the model handles the remaining open-ended operations.

These are design inspirations. The measured scores come from this project's own benchmark.

## Reproduction on a Mac with the cached model

Use the project virtual environment and the existing offline MPS inference worker. Only the worker needs GPU access. Keep the benchmark process that executes generated Python in the restricted environment. The original measurements live under the ignored `runs/` directory. The CSV summaries beside this document can be inspected without the model.

In the first terminal, from the project root, start the worker and keep the printed directory name.

```sh
export DSH_INFERENCE_DIR="$(mktemp -d /tmp/dsh-prompt-XXXXXXXX)"
echo "$DSH_INFERENCE_DIR"
.venv/bin/python -B experiments/local_inference.py --worker "$DSH_INFERENCE_DIR"
```

In a sandboxed terminal, replace the example path with the printed path. Use a fresh run name for each comparison. A named run writes its own CSVs and logs inside `runs/<name>/`.

```sh
export DSH_INFERENCE_DIR=/tmp/dsh-prompt-XXXXXXXX
export DSH_RETRY_RUN="check-$(date +%Y%m%d-%H%M%S)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -B -m unittest experiments.retry_lab.test_retry
.venv/bin/python -B -m experiments.retry_lab.bench train
.venv/bin/python -B -m experiments.retry_lab.replay train old edit restart scaffold hybrid wide example guided
.venv/bin/python -B -m experiments.retry_lab.bench validation --variant wide
.venv/bin/python -B -m experiments.retry_lab.replay validation old edit restart example scaffold hybrid guided
.venv/bin/python -B -m experiments.retry_lab.score
touch "$DSH_INFERENCE_DIR/stop"
```

For scoring only, run `.venv/bin/python -B -m experiments.retry_lab.score` without a worker. Leave `DSH_RETRY_RUN` unset to use the original local logs. The scorer independently rechecks tolerance, input order, first-pass preservation and which IDs each strategy was allowed to retry.

[SandboxAgent](sandbox_agent.py) exposes the experiment through `solve(tasks)`. It calls the unmodified root agent first and replaces only failed answers for which a retry returned a valid number. Nothing in the main project imports it.
