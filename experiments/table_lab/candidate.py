"""Opt-in column planning for table requests only, under the root agent's clock."""
from time import monotonic

from agent import Agent, _route_task
from agent_core.config import LLM_BATCH_SIZE
from agent_core.profiler import build_data_card

from .planner import make_table_request


class TableAgent(Agent):
    def __init__(self, log_model_io=False, *, llm=None):
        if llm is None:
            super().__init__(log_model_io=log_model_io)
        else:
            self.llm = llm
            self.log_model_io = log_model_io
            self.last_batch_log = []
        self._batch = []

    def solve(self, tasks):
        if not any(_route_task(t.get("objective", ""), t.get("files", [])) == "table" for t in tasks):
            return super().solve(tasks)
        # Reuse the root agent's per-index log to distinguish duplicate objectives.
        keep_logs = self.log_model_io
        self.log_model_io = True
        self._batch = tasks
        try:
            return super().solve(tasks)
        finally:
            self._batch = []
            self.log_model_io = keep_logs
            if not keep_logs:
                self.last_batch_log = []

    def generate_programs(self, conversations, max_time=None):
        if not self._batch or max_time is None or max_time < 3:
            return super().generate_programs(conversations, max_time)
        end = monotonic() + max_time
        records = {id(log["messages"]): (t, log) for t, log in zip(self._batch, self.last_batch_log)}
        queue = []
        programs = [""] * len(conversations)
        for i, prompt in enumerate(conversations):
            task, log = records[id(prompt)]
            text, files = task["objective"], task["files"]
            if _route_task(text, files) != "table" or end - monotonic() < 3:
                continue
            try:
                _, settings = build_data_card(text, files)
                plan = make_table_request(text, files, settings)
                if plan:
                    log["plan_messages"] = plan.messages
                    queue.append((i, log, plan))
            except Exception as error:
                log["plan_error"] = str(error)

        remaining = end - monotonic()
        if queue and remaining > 2:
            try:
                replies = self.llm.chat(
                    [log["plan_messages"] for _, log, _ in queue], max_new_tokens=80,
                    temperature=0.0, thinking=False, batch_size=LLM_BATCH_SIZE,
                    max_time=min(6.0, remaining / 3),
                )
            except Exception as error:
                replies = []
                for _, log, _ in queue:
                    log["plan_error"] = str(error)
            for (i, log, plan), reply in zip(queue, replies or []):
                log["plan_reply"] = reply
                try:
                    code = plan.program(reply)
                    if code:
                        programs[i] = code
                        log["plan"] = "table"
                except Exception as error:
                    log["plan_error"] = str(error)

        # Original prompts and the original retry logic handle all other requests.
        pending = [i for i, code in enumerate(programs) if not code]
        remaining = end - monotonic()
        if pending and remaining > 0:
            try:
                replies = super().generate_programs([conversations[i] for i in pending], remaining)
                for i, reply in zip(pending, replies):
                    if isinstance(reply, str):
                        programs[i] = reply
            except Exception as error:
                for i in pending:
                    records[id(conversations[i])][1]["generation_error"] = str(error)
        return programs
