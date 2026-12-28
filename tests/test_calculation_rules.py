import unittest
from unittest.mock import patch

from agent import Agent
from agent_core.calculation_rules import solve_rule


class CalculationRuleTests(unittest.TestCase):
    def test_rule_families_and_rounding(self):
        examples = [
            ("Compute 1 / 3. Round to 2 decimals.", 0.33, "arithmetic"),
            ("The values are 2, 4, 9. What is the median?", 4, "statistics"),
            ("How many days between 2024-02-28 and 2024-03-01?", 2, "dates"),
            ("What is the least common multiple of 6 and 9?", 18, "integers"),
            ("100 euros at 10% compound interest per year. How much after 2 years? "
             "Round to 2 decimals.", 121, "growth"),
            ("What is 15% of 80?", 12, "percentages"),
            ("What is the expected payout? 10 euros with probability 25% and "
             "30 euros with probability 75%.", 25, "expected_value"),
        ]
        for objective, answer, rule in examples:
            with self.subTest(rule=rule):
                self.assertEqual(solve_rule(objective, []), (answer, rule))

    def test_skip_files_and_invalid_calculations(self):
        self.assertIsNone(solve_rule("What is 15% of 80?", ["data.csv"]))
        self.assertIsNone(solve_rule("Compute 1 / 0.", []))
        self.assertIsNone(solve_rule("Compute 1e500.", []))

    @patch("agent.load_llm")
    def test_only_rules_without_logging(self, load_llm):
        agent = Agent()
        tasks = [{"id": "a", "objective": "What is 5 minus 5?", "files": []}]
        self.assertEqual(agent.solve(tasks), [{"id": "a", "answer": 0.0}])
        load_llm.return_value.chat.assert_not_called()
        self.assertEqual(agent.last_batch_log, [])

    @patch("agent.load_llm")
    def test_mixed_batch_keeps_answers_and_logs_in_order(self, load_llm):
        agent = Agent(log_model_io=True)
        model = load_llm.return_value
        model.chat.return_value = ["RESULT = 7"]
        tasks = [
            {"id": "a", "objective": "What is 15% of 80?", "files": []},
            {"id": "b", "objective": "How many days are in a week?", "files": []},
            {"id": "c", "objective": "Compute 3 + 5.", "files": []},
        ]
        answers = agent.solve(tasks)
        self.assertEqual([a["answer"] for a in answers], [12, 7, 8])
        self.assertEqual(len(model.chat.call_args.args[0]), 1)
        logs = agent.last_batch_log
        self.assertEqual([r["id"] for r in logs], ["a", "b", "c"])
        self.assertEqual([r["result"] for r in logs], [12, 7, 8])
        self.assertEqual(logs[0]["rule"], "percentages")
        self.assertEqual(logs[1]["reply"], "RESULT = 7")
        self.assertIsNone(logs[2]["reply"])
