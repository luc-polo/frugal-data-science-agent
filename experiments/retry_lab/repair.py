"""One retry in the sandbox. Inputs contain only fields visible at solve time."""
from concurrent.futures import ThreadPoolExecutor, wait
from time import perf_counter

from agent import _execute_answer
from agent_core.executor import _recover_code
from agent_core.config import MAX_WORKERS, SAFETY_MARGIN_S
from agent_core.profiler import build_data_card
from experiments.experiment_retry import (
    MAX_RETRIES_PER_BATCH, MIN_REPAIR_BUDGET_S, REPAIR_EXECUTION_RESERVE_S,
    REPAIR_TOKEN_LIMIT, _repair_prompt,
)
from .prompts import make_prompt

LIMIT = 40 - SAFETY_MARGIN_S


class Budget:
    def __init__(self, start):
        self.start = start

    def left(self):
        return LIMIT - (perf_counter() - self.start)


def prepare(variant, inp, log):
    files = inp["files"]
    settings = build_data_card(inp["objective"], files)[1] if files else None
    if variant in ("hybrid", "wide", "guided"):
        from .short import plan
        return (settings, *plan(inp, log, settings, guided=variant == "guided"))
    if variant == "old":
        messages = _repair_prompt(log)
    else:
        messages = make_prompt(variant, inp, log, settings)
    return settings, messages, "", variant


def retry(variant, inputs, logs, llm, start):
    clock = Budget(start)
    failed = [(inp, log) for inp, log in zip(inputs, logs, strict=True)
              if log.get("error") and log.get("reply") and "result" not in log]
    if variant not in ("wide", "guided"):
        failed = failed[:MAX_RETRIES_PER_BATCH]
    meta = {"attempts": [], "eligible": [inp["id"] for inp, _ in failed]}
    if not failed or clock.left() < MIN_REPAIR_BUDGET_S:
        return meta
    t0 = perf_counter()
    pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    try:
        prompts = [pool.submit(prepare, variant, inp, log) for inp, log in failed]
        done, _ = wait(prompts, timeout=max(0, clock.left() - REPAIR_EXECUTION_RESERVE_S))
        if len(done) != len(prompts):
            return meta
        plans = []
        prepared = []
        for pair, f in zip(failed, prompts, strict=True):
            try:
                plans.append(f.result())
                prepared.append(pair)
            except Exception as exc:
                meta.setdefault("prep_errors", {})[pair[0]["id"]] = f"{type(exc).__name__}: {exc}"
        if not prepared:
            return meta
        conversations = [m for _, m, _, _ in plans if m is not None]
        meta["prep_s"] = perf_counter() - t0
        budget = clock.left() - REPAIR_EXECUTION_RESERVE_S
        t1 = perf_counter()
        replies = []
        if conversations:
            if budget < 0.5:
                return meta
            replies = llm.chat(conversations, max_new_tokens=REPAIR_TOKEN_LIMIT,
                               temperature=0.0, batch_size=len(conversations),
                               thinking=False, max_time=budget)
        meta.update(generation_s=perf_counter() - t1, budget_s=budget)
        pending = {}
        generated = iter(replies)
        for (inp, log), (opts, messages, prefix, method) in zip(prepared, plans, strict=True):
            reply = next(generated) if messages else ""
            if method == "suffix":
                program = prefix + _recover_code(reply) if reply.strip() else ""
            else:
                program = reply if messages else prefix
            attempt = {"id": inp["id"], "messages": messages, "reply": reply, "method": method}
            if program != reply:
                attempt["program"] = program
            meta["attempts"].append(attempt)
            if program.strip() and clock.left() > 0:
                pending[pool.submit(_execute_answer, program, inp["files"], clock, opts)] = attempt
            else:
                attempt["error"] = "No reply or no time left"
        if pending:
            done, unfinished = wait(pending, timeout=max(0, clock.left()))
            for f in unfinished:
                pending[f]["error"] = "Execution deadline"
            for f in done:
                try:
                    pending[f]["result"] = f.result()
                except Exception as exc:
                    pending[f]["error"] = f"{type(exc).__name__}: {exc}"
        return meta
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
