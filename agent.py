"""Entry point and task routing for the data-science agent."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor, wait

from agent_core.calculation_rules import solve_rule
from agent_core.config import (
    EXECUTION_RESERVE_S,
    LLM_BATCH_SIZE,
    MAX_NEW_TOKENS,
    MAX_RETRIES_PER_BATCH,
    MAX_WORKERS,
    MIN_RETRY_BUDGET_S,
    MODEL_ID,
    PROGRAM_TIMEOUT_S,
    RETRY_EXECUTION_RESERVE_S,
    RETRY_TOKEN_LIMIT,
    SAFETY_MARGIN_S,
)
from agent_core.executor import _recover_code, execute_program
from agent_core.profiler import build_data_card
from agent_core.prompts import build_prompt, build_retry_prompt
from agent_core.table_planning import make_table_request, ready_frame
from agent_core.validation import validate_result
from dsh import Clock, load_llm


def _route_task(objective: str, file_paths: list[str]) -> str:
    """Choose the solver route for one task.

    The routing rules are deliberately simple:

    1. A task without files is a calculation task.
    2. A task with files that mentions fitting or regression is a fit task.
    3. Every other task with files is a table task.

    The function returns ``"calc"``, ``"fit"``, or ``"table"``.
    """
    if not file_paths:
        return "calc"

    objective_lower = objective.lower()
    fit_terms = ("fit ", "regression")

    if any(term in objective_lower for term in fit_terms):
        return "fit"

    return "table"


def _execute_answer(
    reply: str, file_paths: list[str], clock: Clock, csv_settings: dict | None = None
) -> float:
    """Execute and validate a reply within the time left for this batch."""
    timeout_s = min(PROGRAM_TIMEOUT_S, clock.left())
    if timeout_s <= 0:
        raise TimeoutError("No time left to run the program")

    result = execute_program(reply, file_paths, timeout_s=timeout_s, csv_settings=csv_settings)
    return validate_result(result)


class Agent:
    """Coordinate model generation and the deterministic pipeline."""

    retry_limit = MAX_RETRIES_PER_BATCH
    plan_tables = True

    def __init__(self, log_model_io: bool = False):
        self.log_model_io = log_model_io
        self.last_batch_log: list[dict] = []
        self.llm = load_llm(MODEL_ID)

    def solve(self, tasks: list[dict]) -> list[dict]:
        """Orchestrates all the pipeline to return one numeric answer per task in the original order."""
        clock = Clock(seconds=40.0, margin=SAFETY_MARGIN_S)
        self.last_batch_log = []
        if self.log_model_io:
            # Keep one log per input, including tasks answered without the model.
            self.last_batch_log = [{"id": t["id"], "messages": None, "reply": None} for t in tasks]

        # Build the dictionnary that will store future answer to the 8 tasks of this batch
        answers = [{"id": task["id"], "answer": 0.0} for task in tasks]
        # Build the list that will store the prompts of the 8 tasks of this batch
        conversations = []
        task_indices = []
        csv_settings_by_index = {}
        table_settings = {}

        # Build the prompts and all the input data we will feed the LLM with
        for index, task in enumerate(tasks):
            if clock.left() <= EXECUTION_RESERVE_S:
                break

            try:
                objective = task["objective"]
                file_paths = task["files"]
                # Rules only handle recognised calculations without attached files.
                match = solve_rule(objective, file_paths)
                if match is not None:
                    answer, rule = match
                    answers[index]["answer"] = answer
                    if self.log_model_io:
                        self.last_batch_log[index].update(stage="rules", rule=rule, result=answer)
                    continue

                route = _route_task(objective, file_paths)
                # Only the card goes to the LLM. Keep the CSV settings for execution.
                data_card = None
                if file_paths:
                    data_card, csv_settings_by_index[index] = build_data_card(objective, file_paths)
                # Build the prompt associated with this question (deterministic)
                conversation = build_prompt(objective, route, data_card)
            except Exception:
                continue

            conversations.append(conversation)
            task_indices.append(index)
            if route == "table" and self.plan_tables:
                table_settings[index] = csv_settings_by_index[index]
            if self.log_model_io:
                self.last_batch_log[index]["messages"] = conversation

        # Reserve these seconds for running and validating the programs after generation.
        generation_time = clock.left() - EXECUTION_RESERVE_S
        if not conversations or generation_time <= 0:
            return answers

        # Only table questions use column planning. All tasks share the batch clock.
        try:
            if table_settings and generation_time >= 3:
                replies = self._generate_with_tables(
                    tasks, task_indices, conversations, table_settings, clock
                )
            else:
                replies = self.generate_programs(conversations, max_time=generation_time)
        except Exception:
            return answers

        if self.log_model_io:
            for index, reply in zip(task_indices, replies):
                self.last_batch_log[index]["reply"] = reply

        if clock.left() <= 0:
            return answers

        def run_programs(indices, programs, *, retry=False):
            """Use the same executor, CSV settings and clock for both attempts."""
            errors = {}
            pending = {}
            for index, reply in zip(indices, programs):
                if reply.strip():
                    future = workers.submit(
                        _execute_answer, reply, tasks[index]["files"], clock, csv_settings_by_index.get(index)
                    )
                    pending[future] = index

            # Wait for the jobs within the time left in this solve() call.
            finished, _ = wait(pending, timeout=max(0.0, clock.left()))
            for future in finished:
                index = pending[future]
                record = self.last_batch_log[index] if self.log_model_io else None
                try:
                    answer = future.result()
                except Exception as error:
                    errors[index] = f"{type(error).__name__}: {error}"
                    if record is not None:
                        record["retry_error" if retry else "error"] = errors[index]
                else:
                    answers[index]["answer"] = answer
                    if record is not None:
                        if retry:
                            record["initial_error"] = record.pop("error")
                        record["result"] = answer
            return errors

        workers = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        try:
            errors = run_programs(task_indices, replies)
            if not errors or not self.retry_limit or clock.left() < MIN_RETRY_BUDGET_S:
                return answers

            # Select by input order, independently of when the workers finished.
            failed = sorted(errors)[:self.retry_limit]
            retry_prompts = []
            try:
                for index, messages, reply in zip(task_indices, conversations, replies):
                    if index in failed:
                        route = _route_task(tasks[index]["objective"], tasks[index]["files"])
                        retry_prompts.append(build_retry_prompt(messages, _recover_code(reply), errors[index], route))

                corrections = self.llm.chat(
                    retry_prompts,
                    max_new_tokens=RETRY_TOKEN_LIMIT,
                    temperature=0.0,
                    batch_size=len(retry_prompts),
                    thinking=False,
                    max_time=clock.left() - RETRY_EXECUTION_RESERVE_S,
                )
            except Exception:
                return answers

            if self.log_model_io:
                for index, prompt, reply in zip(failed, retry_prompts, corrections):
                    self.last_batch_log[index].update(retry_messages=prompt, retry_reply=reply)
            if clock.left() > 0:
                run_programs(failed, corrections, retry=True)
        finally:
            workers.shutdown(wait=False, cancel_futures=True)

        return answers

    def _generate_with_tables(self, tasks, indices, conversations, table_settings, clock):
        """Plan table operations and keep the original prompts for fitting and calculations."""
        programs = {}
        requests = []
        for index, settings in table_settings.items():
            if clock.left() - EXECUTION_RESERVE_S < 3:
                break
            task = tasks[index]
            try:
                request = make_table_request(task["objective"], task["files"], settings)
                if request:
                    messages = request.messages
                    requests.append((index, request, messages))
                    if self.log_model_io:
                        self.last_batch_log[index]["plan_messages"] = messages
            except Exception as error:
                if self.log_model_io:
                    self.last_batch_log[index]["plan_error"] = str(error)

        remaining = clock.left() - EXECUTION_RESERVE_S
        if requests and remaining > 2:
            try:
                mappings = self.llm.chat(
                    [messages for _, _, messages in requests],
                    max_new_tokens=80, temperature=0.0, thinking=False,
                    batch_size=LLM_BATCH_SIZE, max_time=min(6.0, remaining / 3),
                )
            except Exception as error:
                mappings = []
                if self.log_model_io:
                    for index, _, _ in requests:
                        self.last_batch_log[index]["plan_error"] = str(error)

            for (index, request, _), reply in zip(requests, mappings or []):
                if self.log_model_io:
                    self.last_batch_log[index]["plan_reply"] = reply
                try:
                    code = request.program(reply)
                    if code:
                        programs[index] = code
                        if self.log_model_io:
                            self.last_batch_log[index]["plan"] = "table"
                except Exception as error:
                    if self.log_model_io:
                        self.last_batch_log[index]["plan_error"] = str(error)

        # Keep the original conversations for retries, even when using a shorter prompt.
        pending = []
        for index, messages in zip(indices, conversations):
            if index in programs:
                continue
            prefix = ""
            if index in table_settings and clock.left() - EXECUTION_RESERVE_S >= 3:
                task = tasks[index]
                try:
                    view = ready_frame(task["objective"], task["files"], table_settings[index])
                    if view:
                        messages, prefix = view
                        if self.log_model_io:
                            self.last_batch_log[index]["compact_messages"] = messages
                except (OSError, KeyError, ValueError, TypeError, csv.Error):
                    pass
            pending.append((index, messages, prefix))

        remaining = clock.left() - EXECUTION_RESERVE_S
        if pending and remaining > 0:
            try:
                replies = self.generate_programs([messages for _, messages, _ in pending], max_time=remaining)
            except Exception as error:
                # A failed fallback must leave completed programs intact.
                replies = []
                if self.log_model_io:
                    for index, _, _ in pending:
                        self.last_batch_log[index]["generation_error"] = str(error)
            for (index, _, prefix), reply in zip(pending, replies or []):
                if isinstance(reply, str) and reply.strip():
                    programs[index] = prefix + _recover_code(reply) if prefix else reply

        return [programs.get(index, "") for index in indices]

    def generate_programs(
        self,
        conversations: list[list[dict[str, str]]],
        max_time: float | None = None,
    ) -> list[str]:
        """Generate one Python reply per prepared conversation."""
        return self.llm.chat(
            conversations,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.0,
            batch_size=LLM_BATCH_SIZE,
            thinking=False,
            max_time=max_time,
        )
