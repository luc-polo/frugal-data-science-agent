"""Opt-in sandbox runner. No changes or hooks in the main agent."""
from time import perf_counter

from agent import Agent
from .repair import retry


class SandboxAgent(Agent):
    retry_limit = 0  # Measure each sandbox variant against the original first pass.

    def __init__(self, variant, llm=None):
        if llm is None:
            super().__init__(log_model_io=True)
        else:
            self.llm = llm
            self.log_model_io = True
        self.variant = variant

    def solve(self, tasks):
        start = perf_counter()
        answers = super().solve(tasks)
        self.first_s = perf_counter() - start
        self.before = [a.copy() for a in answers]
        self.repairs = {}
        if self.variant:
            self.repairs = retry(self.variant, tasks, self.last_batch_log, self.llm, start)
            valid = {a["id"]: a["result"] for a in self.repairs["attempts"] if "result" in a}
            for answer in answers:
                if answer["id"] in valid:
                    answer["answer"] = valid[answer["id"]]
        return answers
