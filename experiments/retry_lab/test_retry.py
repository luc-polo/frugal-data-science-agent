"""Synthetic checks for the sandbox only. No weights or challenge data needed."""

import ast
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import Mock, patch

from . import repair
from .sandbox_agent import SandboxAgent


def failure(key, objective="Compute 4 + 5.", files=()):
    task = {"id": key, "objective": objective, "files": list(files)}
    log = {"id": key, "reply": "RESULT = missing", "error": "NameError: missing",
           "messages": [{"role": "user", "content": objective}]}
    return task, log


class RetryTests(unittest.TestCase):
    def test_sandbox_returns_ordered_answers_and_preserves_valid_results(self):
        llm = Mock()
        llm.chat.side_effect = [
            ["RESULT = 7", "RESULT = missing", "RESULT = missing"],
            ["RESULT = 9", "RESULT = float('nan')"],
        ]
        instance = SandboxAgent("edit", llm)
        tasks = [failure(i, "Synthetic objective")[0] for i in range(3)]
        answers = instance.solve(tasks)
        self.assertEqual(answers, [{"id": 0, "answer": 7}, {"id": 1, "answer": 9}, {"id": 2, "answer": 0}])
        self.assertEqual([a["answer"] for a in instance.before], [7, 0, 0])

    def test_limit_and_preserve_accepted_zero(self):
        tasks, logs = zip(*(failure(i) for i in range(5)))
        logs[1]["result"] = 0.0  # Even a stale error must not trigger a retry.
        original = deepcopy(logs)
        llm = Mock()
        llm.chat.return_value = ["RESULT = 9"] * 3
        meta = repair.retry("old", tasks, logs, llm, perf_counter())
        self.assertEqual([(a["id"], a.get("result")) for a in meta["attempts"]],
                         [(0, 9), (2, 9), (3, 9)])
        self.assertEqual(logs, original)
        llm.chat.assert_called_once()
        options = llm.chat.call_args.kwargs
        self.assertEqual(options["batch_size"], 3)
        self.assertLessEqual(options["max_time"], repair.LIMIT - repair.REPAIR_EXECUTION_RESERVE_S)

    def test_too_little_time_skips_preparation_and_generation(self):
        task, log = failure(1)
        llm = Mock()
        start = perf_counter() - repair.LIMIT + repair.MIN_REPAIR_BUDGET_S - 1
        with patch.object(repair, "prepare") as prepare:
            meta = repair.retry("hybrid", [task], [log], llm, start)
        self.assertEqual(meta["attempts"], [])
        prepare.assert_not_called()
        llm.chat.assert_not_called()

    def test_mixed_local_and_generated_replies_keep_their_task(self):
        tasks, logs = zip(failure("first"), failure("local"), failure("last"))
        logs[1].update(reply="from sympy import Rational\nRESULT = Rational(2, 3)",
                       error="TypeError: Object of type Rational is not JSON serializable")
        llm = Mock()
        llm.chat.return_value = ["RESULT = 9", "RESULT = float('nan')"]
        meta = repair.retry("hybrid", tasks, logs, llm, perf_counter())
        first, local, last = meta["attempts"]
        self.assertEqual(len(llm.chat.call_args.args[0]), 2)
        self.assertEqual(first["result"], 9)
        self.assertEqual(local["method"], "scalar")
        self.assertAlmostEqual(local["result"], 2 / 3)
        self.assertIn("non-finite", last["error"])
        self.assertNotIn("result", last)

    def test_suffix_reuses_objective_specific_csv_settings(self):
        llm = Mock()
        llm.chat.return_value = ["```python\nprint(df['qty'].sum())\n```"]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sales.csv"
            path.write_text("id,qty\n1,2\n1,2\n2,3\n3,-99\n", encoding="utf-8")
            task, log = failure(1, "Sum qty. sales.csv contains duplicated rows; keep one copy "
                                "of each. A qty of -99 means missing.", [str(path)])
            meta = repair.retry("hybrid", [task], [log], llm, perf_counter())
        attempt, = meta["attempts"]
        self.assertEqual(attempt["method"], "suffix")
        self.assertEqual(attempt["result"], 5)

    def test_fit_scaffold_is_a_prompt_but_complete_hybrid_fit_is_local(self):
        task, log = failure(1, "Fit a linear regression with an intercept of cost on weight, "
                            "using rows of train.csv with a year of 2022 or later. What is the "
                            "predicted cost for the parcel 42 of test.csv? Round to 2 decimals.",
                            ["train.csv", "test.csv"])
        common = ("  'pid' (int64) = Parcel identifier\n  'yr' (int64) = Year\n"
                  "  'kg' (float64) = Weight\n  'fee' (float64) = Handling fee\n")
        schema = ("tables['train.csv']\n" + common + "  'usd' (float64) = Cost\n"
                  "tables['test.csv']\n" + common)
        with patch.object(repair, "build_data_card", return_value=("", {})), \
                patch("experiments.retry_lab.prompts.schema_card", return_value=schema), \
                patch("experiments.retry_lab.short.schema_card", return_value=schema):
            _, messages, _, _ = repair.prepare("scaffold", task, log)
            _, local, program, method = repair.prepare("hybrid", task, log)
        self.assertIsNone(local)
        self.assertEqual(method, "regression")
        ast.parse(program)
        self.assertIn(program, messages[-1]["content"])
        self.assertIn("x = ['kg']", program)
        self.assertIn("d['yr'] >= 2022", program)
        self.assertIn("t['pid'] == 42", program)
        self.assertIn("RESULT =", program)
