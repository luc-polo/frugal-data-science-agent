"""Integration checks for compact prompts on unsupported table questions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from experiments.table_lab.compact import CompactAgent
from experiments.table_lab.test_tables import DATES, fixtures


class FallbackTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.files = fixtures(Path(tmp.name))
        self.model = Mock()
        self.agent = CompactAgent(log_model_io=True, llm=self.model)

    def test_prepared_frame_and_unmodified_fit_prompt(self):
        question = "Return the sum of all recorded turbine outputs." + DATES
        fit = "Fit a linear regression on the attached data."
        self.model.chat.return_value = ["```python\nprint(df['P'].sum())\n```", "RESULT = 1"]
        results = self.agent.solve([dict(id="t", files=self.files[1:], objective=question),
                                    dict(id="f", files=self.files[1:], objective=fit)])
        self.assertEqual([r["answer"] for r in results], [24, 1])
        table, regression = self.agent.last_batch_log
        self.assertIn("df['P']", table["compact_messages"][1]["content"])
        self.assertIn("DATA CARD", table["messages"][1]["content"])
        self.assertNotIn("compact_messages", regression)
        self.assertIn("DATA CARD", regression["messages"][1]["content"])

    def test_retry_uses_the_original_context_and_full_program(self):
        question = "Calculate the total power output." + DATES
        self.model.chat.side_effect = [["RESULT = df['unknown'].sum()"], ["RESULT = tables['units.csv']['P'].sum()"]]
        answer = self.agent.solve([dict(id=1, files=self.files[1:], objective=question)])
        self.assertEqual(answer[0]["answer"], 24)
        log, = self.agent.last_batch_log
        self.assertIn("DATA CARD", log["retry_messages"][1]["content"])
        self.assertIn("df = tables['units.csv']", log["retry_messages"][2]["content"])

    def test_uncertain_join_uses_normal_fallback(self):
        question = "Calculate mean power by region status." + DATES
        self.model.chat.return_value = ["RESULT = 0"]
        self.agent.solve([dict(id=3, files=self.files, objective=question)])
        self.assertNotIn("compact_messages", self.agent.last_batch_log[0])
