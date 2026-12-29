"""Batch routing and timing without local weights or task labels."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent_core.config import EXECUTION_RESERVE_S, SAFETY_MARGIN_S
from experiments.table_lab.candidate import TableAgent, make_table_request
from experiments.table_lab.test_tables import fixtures


class RoutingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        paths = fixtures(Path(directory.name))[1:]
        text = "What is the 75th percentile of the power output over all turbines?"
        self.table = {"id": "T", "objective": text, "files": paths}
        self.fit = {"id": "F", "objective": "Fit a linear regression. " + text, "files": paths}
        self.calc = {"id": "C", "objective": "Compute an unspecified statistic.", "files": []}
        self.rule = {"id": "R", "objective": "What is 15% of 80?", "files": []}
        self.llm = Mock()

    @patch("experiments.table_lab.candidate.make_table_request", wraps=make_table_request)
    def test_only_table_plans_even_with_mixed_inputs(self, planner):
        agent = TableAgent(log_model_io=True, llm=self.llm)
        self.llm.chat.side_effect = [['["P"]'], ["RESULT = 7", "RESULT = 9"], ["RESULT = 5"]]
        tasks = [self.fit, self.rule, self.table, self.calc]
        self.assertEqual(agent.solve(tasks), [
            {"id": t["id"], "answer": a} for t, a in zip(tasks, (7, 12, 8.5, 9))
        ])
        self.assertEqual([r["id"] for r in agent.last_batch_log if "plan_messages" in r], ["T"])
        self.assertEqual([a["answer"] for a in agent.solve([self.fit, self.rule])], [5, 12])
        planner.assert_called_once()
        self.assertEqual([len(c.args[0]) for c in self.llm.chat.call_args_list], [1, 2, 1])

    @patch("experiments.table_lab.candidate.monotonic", return_value=0.0)
    def test_failed_mapping_keeps_original_retry_and_deadline(self, now):
        def replies(*args, **kwargs):
            now.return_value += 4
            return (['["missing"]'], ["RESULT = 1/0"], ["RESULT = 13"])[self.llm.chat.call_count - 1]

        self.llm.chat.side_effect = replies
        agent = TableAgent(llm=self.llm)
        self.assertEqual(agent.solve([self.table]), [{"id": "T", "answer": 13}])
        _, initial, retry = self.llm.chat.call_args_list
        self.assertLessEqual(initial.kwargs["max_time"], 40 - EXECUTION_RESERVE_S - SAFETY_MARGIN_S - 4)
        self.assertIn("ZeroDivisionError", retry.args[0][0][-1]["content"])
        self.assertEqual(agent.last_batch_log, [])
