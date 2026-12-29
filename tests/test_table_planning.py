import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent import Agent
from agent_core.profiler import build_data_card
from agent_core.prompts import build_prompt


@patch("agent.load_llm")
class TablePlanningTests(unittest.TestCase):
    def files(self, contents):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        paths = []
        for name, body in contents.items():
            path = Path(directory.name) / name
            path.write_text(body, encoding="utf-8")
            paths.append(str(path))
        return paths

    def setUp(self):
        paths = self.files({
            "units.csv": "id,P\n1,2\n2,4\n3,8\n4,10\n",
            "data_dictionary.csv": (
                "file,column,description,unit\n"
                "units.csv,id,Turbine identifier,\nunits.csv,P,Power output,MW\n"
            ),
        })
        question = "What is the 75th percentile of the power output over all turbines?"
        self.table = {"id": "table", "objective": question, "files": paths}

    def test_only_table_uses_column_selection_in_mixed_batch(self, load_llm):
        paths = self.files({
            "train.csv": "x,y\n1,4\n2,7\n3,10\n",
            "test.csv": "x\n4\n5\n",
            "data_dictionary.csv": (
                "file,column,description,unit\ntrain.csv,x,Wind speed,\n"
                "train.csv,y,Power output,\ntest.csv,x,Wind speed,\n"
            ),
        })
        question = ("Fit a linear regression with an intercept of the power output on the "
                    "wind speed, using the turbines of train.csv. What is the intercept?")
        fit = {"id": "fit", "objective": question, "files": paths}
        calc = {"id": "calc", "objective": "What is 15% of 80?", "files": []}
        model = load_llm.return_value
        model.chat.side_effect = [['["P"]'], ["RESULT = 1"]]
        answers = Agent().solve([fit, calc, self.table])
        self.assertEqual(answers, [
            {"id": "fit", "answer": 1}, {"id": "calc", "answer": 12}, {"id": "table", "answer": 8.5}
        ])
        plan, generate = model.chat.call_args_list
        self.assertEqual(len(plan.args[0]), 1)
        self.assertIn("Turbine identifier", plan.args[0][0][1]["content"])
        card, _ = build_data_card(question, paths)
        self.assertEqual(generate.args[0], [build_prompt(question, "fit", card)])

    def test_wrong_column_falls_back_to_prepared_table(self, load_llm):
        model = load_llm.return_value
        model.chat.side_effect = [['["id"]'], ["```python\nprint(df['P'].quantile(0.75))\n```"]]
        self.assertEqual(Agent().solve([self.table]), [{"id": "table", "answer": 8.5}])
        _, generate = model.chat.call_args_list
        self.assertIn("df['P']", generate.args[0][0][1]["content"])

    def test_retry_uses_original_prompt_and_complete_program(self, load_llm):
        task = dict(self.table, objective="Calculate total power output.")
        model = load_llm.return_value
        model.chat.side_effect = [["RESULT = df['bad'].sum()"], ["RESULT = tables['units.csv']['P'].sum()"]]
        self.assertEqual(Agent().solve([task]), [{"id": "table", "answer": 24}])
        initial, retry = model.chat.call_args_list
        self.assertIn("df['P']", initial.args[0][0][1]["content"])
        messages = retry.args[0][0]
        card, _ = build_data_card(task["objective"], task["files"])
        self.assertEqual(messages[:2], build_prompt(task["objective"], "table", card))
        self.assertIn("df = tables['units.csv']", messages[2]["content"])
        self.assertIn("KeyError", messages[3]["content"])
