"""Use spare batch time for one error-guided program repair."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait

from agent import Agent, _execute_answer
from agent_core.config import MAX_WORKERS, SAFETY_MARGIN_S
from dsh import Clock

MAX_RETRIES_PER_BATCH = 3
MIN_REPAIR_BUDGET_S = 5.0
REPAIR_EXECUTION_RESERVE_S = 2.5
REPAIR_TOKEN_LIMIT = 256


def _repair_prompt(record: dict) -> list[dict]:
    code = record["reply"]
    if len(code) > 2400:
        code = code[:1200] + "\n...\n" + code[-1200:]
    error = record["error"][-600:]
    instruction = (
        f"Running your program failed:\n{error}\n\n"
        "Fix the cause using the original objective and data dictionary. "
        "Return a complete, short Python program, with no fences or prose. "
        "Assign one finite numeric value to RESULT."
    )
    return [
        *record["messages"],
        {"role": "assistant", "content": code},
        {"role": "user", "content": instruction},
    ]


class RetryAgent(Agent):
    """Keep accepted answers and repair up to three failed programs."""

    retry_limit = 0  # Only run this experiment's retry when using the main agent.

    def solve(self, tasks: list[dict]) -> list[dict]:
        clock = Clock(seconds=40.0, margin=SAFETY_MARGIN_S)
        original_logging = self.log_model_io
        self.log_model_io = True
        try:
            answers = super().solve(tasks)
            self._repair_failed_programs(tasks, answers, clock)
            return answers
        finally:
            self.log_model_io = original_logging
            if not original_logging:
                self.last_batch_log = []

    def _repair_failed_programs(
        self, tasks: list[dict], answers: list[dict], clock: Clock
    ) -> None:
        failed = [
            record for record in self.last_batch_log
            if record.get("error") and record.get("reply") and "result" not in record
        ][:MAX_RETRIES_PER_BATCH]
        if not failed or clock.left() < MIN_REPAIR_BUDGET_S:
            return

        conversations = [_repair_prompt(record) for record in failed]
        try:
            replies = self.llm.chat(
                conversations,
                max_new_tokens=REPAIR_TOKEN_LIMIT,
                temperature=0.0,
                batch_size=len(conversations),
                thinking=False,
                max_time=clock.left() - REPAIR_EXECUTION_RESERVE_S,
            )
        except Exception:
            return
        if clock.left() <= 0:
            return

        files = {task["id"]: task["files"] for task in tasks}
        by_id = {answer["id"]: answer for answer in answers}
        workers = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        try:
            pending = {}
            for record, reply in zip(failed, replies):
                if reply.strip():
                    record["retry_reply"] = reply
                    future = workers.submit(_execute_answer, reply, files[record["id"]], clock)
                    pending[future] = record
            finished, _ = wait(pending, timeout=max(0.0, clock.left()))
            for future in finished:
                record = pending[future]
                try:
                    answer = future.result()
                except Exception as error:
                    record["stage"] = "repair_failed"
                    record["retry_error"] = f"{type(error).__name__}: {error}"
                else:
                    record["stage"] = "repaired"
                    record["initial_error"] = record.pop("error")
                    record["result"] = answer
                    by_id[record["id"]]["answer"] = answer
        finally:
            workers.shutdown(wait=False, cancel_futures=True)
