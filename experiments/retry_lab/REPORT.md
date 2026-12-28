# Retry experiments on Qwen2.5-Coder-1.5B

**The hybrid retry selected on development raised validation accuracy from 21/36 (58.3%) to 30/36 (83.3%).** It recovered 9 of 12 failed programs and kept every correct answer. The five live batches averaged 22.35 seconds, including 4.39 seconds for retries. The slowest took 35.64 seconds against the 40-second limit.

The agent, submission, model weights and original retry implementation are unchanged. The separate 36-task project holdout remains unused. This experiment used the project's existing development and experiment validation splits, both drawn from its public tuning pool.

**For a prompt-only change, use the targeted edit.** It raised validation accuracy to 24/36 (66.7%) with the original three-retry cap. It fixed three table tasks. The best hybrid solved two of those five failed table tasks, alongside its stronger regression and calculation results. It would take a separate experiment to establish whether combining the two approaches helps.

## Where the nine gains came from

| Family | First pass | Hybrid | What helped |
| --- | ---: | ---: | --- |
| Regression | 1/7 | 7/7 | Matched requested features to column descriptions and ran six complete sklearn programs built by rules. |
| Calculations | 11/12 | 12/12 | Converted one SymPy scalar to a Python float so the harness could read it. |
| Tables | 9/17 | 11/17 | Passed Qwen a prepared DataFrame and asked for the final calculation. Two of five model retries were correct. |
| **Overall** | **21/36** | **30/36** | **Seven gains from local code and two from model retries.** |

The most useful change was to decide what Qwen still needed to write. A complete regression draft can already include the training filter, predictors, target encoding, model, statistic and rounding. Asking the model to rewrite that draft reintroduced errors. On development, Qwen's rewrites solved 7 of the 19 failed regressions. Running the drafts directly solved all 19.

## Strategy comparison

The first six retry strategies use the first three eligible failures per batch. The last two lift that cap. Each task still gets at most one retry. A fix counts only if it returns a valid answer within the task's numerical tolerance.

| Strategy | Dev correct | Dev fixes | Dev mean | Validation correct | Validation fixes | Validation mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No retry | 59/108 | — | 15.26 s | 21/36 | — | 17.97 s |
| Original retry | 61/108 | 2/32 | 27.70 s† | 21/36 | 0/10 | 26.91 s† |
| Targeted edit | 65/108 | 6/32 | 23.85 s† | 24/36 | 3/10 | 25.46 s† |
| Fresh schema prompt | 65/108 | 6/32 | 26.37 s† | 23/36 | 2/10 | 27.27 s† |
| One worked example | 60/108 | 1/32 | 17.81 s† | 21/36 | 0/10 | 20.96 s† |
| Regression draft in prompt | 70/108 | 11/32 | 29.63 s† | 25/36 | 4/10 | 27.51 s† |
| Hybrid, up to three | 84/108 | 25/32 | 20.23 s† | 28/36 | 7/10 | 21.98 s† |
| **Hybrid, all failures** | **85/108** | **26/35** | **20.94 s†** | **30/36** | **9/12** | **22.35 s** |
| Hybrid, one-line example | 84/108 | 25/35 | 18.45 s† | 28/36 | 7/12 | 20.17 s† |

† Estimated from a paired replay. Unmarked times come from live execution.

Keeping the original cap, the hybrid scored 28/36. Removing the cap allowed it to run two more local regression repairs, both correct. The number of validation tasks sent back to Qwen stayed at five.

The live validation run used the strategy with the highest development score, selected before validation. We saved its first-pass replies, errors and remaining time to replay the other strategies. Development used a fresh first pass and the same replay procedure. A replay generates and executes new repairs. Its total batch time is an estimate based on the saved first pass plus the measured retry. All runs used the Mac GPU, with 14 development batches and five validation batches. Model loading is excluded.

## What the prompts changed

- **Original retry.** Returning the failed code and the error often caused Qwen to repeat the mistake. On development, it reproduced the entire original reply verbatim 13 times in 32 attempts.
- **Targeted edit.** Showing the exception, failing line where available, and one specific correction eliminated exact repeats. It fixed six development tasks. Eleven attempts failed because the rewrite omitted a variable or import.
- **Fresh schema prompt.** Starting over with prepared column types and values also fixed six tasks. Only two successes overlapped with the targeted edit. Nine retries produced a number, three of which were wrong. Twenty-two replies still contained a call to `read_csv`.
- **One worked example.** Showing an unrelated parcel problem and its full solution caused 22 of 32 development replies to contain just a number. The harness requires an executable calculation assigning `RESULT`. Only one retry was correct.
- **Regression draft in the prompt.** All 19 regression rewrites began with prose. Eight returned syntax errors. This helps explain why the full solution often did poorly under the 256-token limit.
- **Hybrid with a one-line example.** Short output improved the number of development retries producing valid scalars from 28 to 32 out of 35. The number of correct repairs fell from 26 to 25. Executability alone would have selected the wrong strategy.

## What still fails

All six remaining validation misses were table questions. Two joins and one group calculation failed on retry. One used a missing column, one returned a list of counts and one produced incomplete code. Three other first-pass programs returned finite but incorrect scalars. Those answers never triggered a retry. The next experiment should test checks for the requested aggregation and filter before accepting a table result.

These results apply to the observed questions. The regression rules depend on familiar wording and unambiguous schema matches. The validation set has only seven regressions and was used in earlier project experiments. It cannot establish how the rules will perform on new phrasing or on the private challenge. Timings are single measurements on this Mac and can vary with device load and reply length.

## Evidence and reproduction

[Methods, prompt variants, research sources and rerun commands](METHOD.md) · [Overall scores](comparison.csv) · [Individual repairs](retry_outcomes.csv) · [Batch timings](batch_times.csv) · [Model revision and source hashes](snapshot.json)

The local `runs/` directory holds full conversations, first attempts, retry code, errors and times. The CSVs omit raw replies and file paths. The [sandbox agent](sandbox_agent.py) is opt-in. The [tests](test_retry.py) use synthetic data.
