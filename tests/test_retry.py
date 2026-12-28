import unittest
from unittest.mock import patch

from agent import Agent


def task(index):
    return {"id": index, "objective": f"Find the missing value for case {index}.", "files": []}


@patch("agent.load_llm")
class RetryTests(unittest.TestCase):
    def test_only_first_three_failures_retry_in_input_order_without_logging(self, load_llm):
        model = load_llm.return_value
        model.chat.side_effect = [
            ["RESULT = missing", "RESULT = 0", "RESULT = [2]", "", "RESULT = 1/0", "RESULT = None"],
            ["RESULT = 1", "RESULT = 3", "RESULT = 5"],
        ]
        agent = Agent()
        answers = agent.solve([task(i) for i in range(6)])
        self.assertEqual([a["answer"] for a in answers], [1, 0, 3, 0, 5, 0])
        first, retry = model.chat.call_args_list
        self.assertEqual([p[:2] for p in retry.args[0]], [first.args[0][i] for i in (0, 2, 4)])
        self.assertEqual(retry.kwargs["max_new_tokens"], 256)
        self.assertEqual(retry.kwargs["temperature"], 0)
        self.assertEqual(agent.last_batch_log, [])

    def test_recovered_code_feedback_and_failed_retry(self, load_llm):
        model = load_llm.return_value
        model.chat.side_effect = [
            ["```python\nprint(1 / 0)\n```", "RESULT = [1]"],
            ["RESULT = 4", "RESULT = float('nan')"],
        ]
        agent = Agent(log_model_io=True)
        answers = agent.solve([task(0), task(1)])
        self.assertEqual([a["answer"] for a in answers], [4, 0])
        fixed, failed = agent.last_batch_log
        self.assertEqual(fixed["retry_messages"][2]["content"], "RESULT = 1 / 0")
        feedback = fixed["retry_messages"][3]["content"]
        self.assertIn("Failing line: RESULT = 1 / 0", feedback)
        self.assertIn("Exception: ZeroDivisionError", feedback)
        self.assertIn("initial_error", fixed)
        self.assertIn("non-finite", failed["retry_error"])
        self.assertEqual(model.chat.call_count, 2)

    def test_insufficient_time_or_generation_failure_keeps_first_answers(self, load_llm):
        for remaining, expected_calls in [(4, 1), (6, 2)]:
            with self.subTest(remaining=remaining), patch("agent.Clock") as clock:
                clock.return_value.left.return_value = 37
                model = load_llm.return_value
                model.reset_mock()

                def generate(*args, **kwargs):
                    if model.chat.call_count > 1:
                        raise RuntimeError("unavailable")
                    clock.return_value.left.return_value = remaining
                    return ["RESULT = 7", "RESULT = None"]

                model.chat.side_effect = generate
                answers = Agent().solve([task(0), task(1)])
                self.assertEqual([a["answer"] for a in answers], [7, 0])
                self.assertEqual(model.chat.call_count, expected_calls)
                if expected_calls == 2:
                    self.assertEqual(model.chat.call_args.kwargs["max_time"], 3.5)
