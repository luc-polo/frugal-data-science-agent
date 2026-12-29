"""Opt-in CSV planning stage inside the current agent's generation budget."""
from time import monotonic

from agent import Agent, _route_task
from agent_core.config import LLM_BATCH_SIZE, MODEL_ID
from agent_core.profiler import build_data_card
from dsh import ALLOWED_MODELS, load_llm

from .fit import make_fit_request
from .table import make_table_request


class CsvAgent(Agent):
    """Reuse routing, calculations, CSV preparation, execution and retries unchanged."""

    def __init__(self, log_model_io=False, *, llm=None, model_id=MODEL_ID, mode="both"):
        if model_id not in ALLOWED_MODELS or mode not in ("fit", "table", "both"):
            raise ValueError("Unsupported model or experiment mode")
        self.llm = llm if llm is not None else load_llm(model_id)
        self.mode = mode
        self.log_model_io = log_model_io
        self.last_batch_log = []
        self._tasks = []

    def solve(self, tasks):
        # The base agent records the exact conversation object at the input index.
        # This keeps duplicate objectives and tasks skipped by rules aligned.
        keep_logs = self.log_model_io
        self.log_model_io = True
        self._tasks = tasks
        try:
            return super().solve(tasks)
        finally:
            self._tasks = []
            self.log_model_io = keep_logs
            if not keep_logs:
                self.last_batch_log = []

    def generate_programs(self, conversations, max_time=None):
        if not self._tasks or max_time is None or max_time < 3:
            return super().generate_programs(conversations, max_time)
        end = monotonic() + max_time
        records = {id(log["messages"]): (task, log)
                   for task, log in zip(self._tasks, self.last_batch_log) if log["messages"]}
        requests = {}
        for i, messages in enumerate(conversations):
            task, log = records[id(messages)]
            objective, files = task["objective"], task["files"]
            route = _route_task(objective, files)
            if not files or self.mode not in (route, "both") or end - monotonic() < 3:
                continue
            try:
                # The root agent keeps settings local to solve(). Re-profile only
                # candidate tasks, using the same read-only profiler and deadline.
                _, settings = build_data_card(objective, files)
                build = make_fit_request if route == "fit" else make_table_request
                request = build(objective, files, settings)
                if request:
                    log["plan_messages"] = request.messages
                    requests[i] = (request, log, route)
            except Exception as exc:
                log["plan_error"] = str(exc)

        programs = [""] * len(conversations)
        remaining = end - monotonic()
        if requests and remaining > 2:
            try:
                replies = self.llm.chat(
                    [log["plan_messages"] for _, log, _ in requests.values()],
                    max_new_tokens=80, temperature=0.0, thinking=False,
                    batch_size=LLM_BATCH_SIZE, max_time=min(6.0, remaining / 3),
                )
                for (i, (request, log, route)), reply in zip(requests.items(), replies):
                    log["plan_reply"] = reply
                    try:
                        program = request.program(reply)
                        if program:
                            programs[i] = program
                            log["plan"] = route
                    except Exception as exc:
                        log["plan_error"] = str(exc)
            except Exception as exc:
                for _, log, _ in requests.values():
                    log["plan_error"] = str(exc)

        # Unsupported or rejected plans take the full original code generation path.
        # A failed fallback call must not discard the accepted plans.
        pending = [i for i, program in enumerate(programs) if not program]
        remaining = end - monotonic()
        if pending and remaining > 0:
            try:
                replies = super().generate_programs([conversations[i] for i in pending], remaining)
                for i, reply in zip(pending, replies):
                    if isinstance(reply, str):
                        programs[i] = reply
            except Exception as exc:
                for i in pending:
                    records[id(conversations[i])][1]["generation_error"] = str(exc)
        return programs
