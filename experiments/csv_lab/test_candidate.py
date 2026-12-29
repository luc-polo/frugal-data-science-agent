"""Batch and failure paths without model weights, training tasks or tuning labels."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent_core.config import EXECUTION_RESERVE_S, SAFETY_MARGIN_S
from experiments.csv_lab.candidate import CsvAgent
from experiments.csv_lab.test_fit import LINEAR, PREDICTORS, turbine_files


class BatchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        paths = turbine_files(Path(directory.name))
        self.fit = {"id": "request-z", "objective": LINEAR, "files": paths}
        self.direct = {"id": "request-c", "objective": "What is 15% of 80?", "files": []}
        self.free = {"id": "request-a", "objective": "Calculate an unspecified statistic.", "files": []}
        self.model = Mock()
        self.agent = CsvAgent(log_model_io=True, llm=self.model)

    @patch("experiments.csv_lab.candidate.monotonic", return_value=0.0)
    def test_partial_plan_batched_fallback_and_time_accounting(self, now):
        # A truncated second mapping must leave the other tasks aligned.
        def replies(conversations, **options):
            if self.model.chat.call_count == 1:
                now.return_value += 4.0
                return [PREDICTORS, '["E1",']
            return ["RESULT = 16", "RESULT = 17"]

        self.model.chat.side_effect = replies
        tasks = [self.fit, self.direct, self.free, dict(self.fit, id="request-q")]
        results = self.agent.solve(tasks)
        self.assertEqual(results, [
            {"id": t["id"], "answer": value} for t, value in zip(tasks, [26, 12, 16, 17])
        ])
        self.assertEqual([row["id"] for row in self.agent.last_batch_log], [t["id"] for t in tasks])
        plan, fallback = self.model.chat.call_args_list
        self.assertEqual([len(c.args[0]) for c in (plan, fallback)], [2, 2])
        budget = 40 - EXECUTION_RESERVE_S - SAFETY_MARGIN_S
        self.assertTrue(0 < plan.kwargs["max_time"] < budget)
        self.assertTrue(0 < fallback.kwargs["max_time"] <= budget - 4.0)
        self.assertEqual(self.agent.solve([self.direct]), [{"id": self.direct["id"], "answer": 12}])
        self.assertEqual(self.model.chat.call_count, 2)

    def test_planner_exception_preserves_original_codegen_and_retry(self):
        self.model.chat.side_effect = [RuntimeError("unavailable"), ["RESULT = 1/0"], ["RESULT = 29"]]
        results = self.agent.solve([self.direct, self.fit])
        self.assertEqual([row["answer"] for row in results], [12, 29])
        _, initial, retry = self.model.chat.call_args_list
        self.assertIn(LINEAR, initial.args[0][0][1]["content"])
        self.assertIn("ZeroDivisionError", retry.args[0][0][-1]["content"])

    def test_codegen_failure_preserves_planned_result_without_logging(self):
        self.model.chat.side_effect = [[PREDICTORS], RuntimeError("unavailable")]
        agent = CsvAgent(llm=self.model)
        results = agent.solve([self.free, self.fit])
        self.assertEqual([row["answer"] for row in results], [0, 26])
        self.assertEqual(agent.last_batch_log, [])
