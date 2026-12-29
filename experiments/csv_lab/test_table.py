"""Synthetic tables with shuffled paths, normalized keys and independent expected results."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent import _execute_answer
from agent_core.profiler import build_data_card
from dsh import Clock
from experiments.csv_lab.table import make_table_request


class TableTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        (self.path / "units.csv").write_text(
            "u;xx;P;L;dt\n1;A;7,5 MW;12;2023-05-01\n"
            "2;B;11,5 MW;11;2023-05-02\n2;B;11,5 MW;11;2023-05-02\n"
            "3;B;5,5 MW;13;2024-01-03\n4;C;?;4;2024-05-03\n5;C;10,5 MW;12;2024-09-10\n"
        )
        (self.path / "farms.csv").write_text("fCode,ha\na,50\nb,90\nc,70\n")
        (self.path / "data_dictionary.csv").write_text(
            "file,column,description,unit\nunits.csv,u,Turbine identifier,\n"
            "units.csv,xx,Farm code,\nunits.csv,P,Power output,MW\n"
            "units.csv,L,Blade span,m\nunits.csv,dt,Installation date,\n"
            "farms.csv,fCode,Farm identifier,\nfarms.csv,ha,Field size,hectares\n"
        )

    def plan(self, question, reply, *, join=False):
        text = (question + " Missing values are written '?'. "
                "Some turbines appear twice in units.csv: count each turbine once.")
        self.files = [str(self.path / name) for name in ("data_dictionary.csv", "units.csv")]
        if join:
            text += " farms.csv writes the farm key in lower case."
            self.files.insert(0, str(self.path / "farms.csv"))
        _, self.settings = build_data_card(text, self.files)
        request = make_table_request(text, self.files, self.settings)
        return request.program(reply) if request else None

    def check(self, question, reply, expected, **kwargs):
        program = self.plan(question, reply, **kwargs)
        self.assertIsNotNone(program)
        self.assertAlmostEqual(_execute_answer(program, self.files, Clock(), self.settings), expected)

    def test_normalized_join_and_threshold(self):
        question = ("What is the median power output of the turbines that belong to a farm "
                    "with a field size of at least 70 (in MW)?")
        self.check(question, '["P", "ha"]', 10.5, join=True)
        for reply in ('["ha","P"]', '["P","L"]', '["P","P"]', '["u","ha"]', 'RESULT = 1'):
            with self.subTest(reply=reply):
                self.assertIsNone(self.plan(question, reply, join=True))

    def test_filtered_year_groups(self):
        self.check("Compute the total power output for each year of the installation date. "
                   "Consider only the turbines with a blade span of at least 12 m. "
                   "What is the difference between the largest and the smallest of these values?",
                   '["P", "dt", "L"]', 8.5)

    def test_group_row_counts_include_missing_measures(self):
        self.check("Compute the number of turbines for each year of the installation date. "
                   "What is the largest of these values?", '["dt"]', 3)

    def test_median_of_rowwise_ratios(self):
        self.check("Consider the output ratio (the power output divided by the blade span). "
                   "What is its median over the turbines?", '["P", "L"]', 0.75)

    def test_no_silent_loss_of_extra_conditions(self):
        for question in (
            "Use only turbines installed in 2024. What is the median power output over all turbines?",
            "What is the median power output of the turbines with a blade span of at least 12 m in 2024?",
            "What is the median power output of the turbines with a blade span of at least 12 m and at most 18 m?",
        ):
            with self.subTest(question=question):
                reply = '["P", "L"]' if "blade span" in question else '["P"]'
                self.assertIsNone(self.plan(question, reply))
