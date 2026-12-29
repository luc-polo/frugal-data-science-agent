"""Out-of-domain tables run through the production CSV loader and Python runner."""
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent import _execute_answer
from agent_core.profiler import build_data_card
from dsh import Clock
from experiments.table_lab.planner import make_table_request


DATES = " Dates are written day/month/year. Leave missing or unrecorded values out."


def fixtures(path):
    (path / "units.csv").write_text(
        "k;P;built;firm;L;zone;arr\n"
        "9;2;01/04/2023;WindCo;1;NE;02/04/2023\n"
        "1;8;01/04/2023;WindCo;2;WE;03/04/2023\n"
        "7;4;30/03/2023;WindCo;4;NE;04/04/2023\n"
        "4;10;25/04/2023;Other;0;SO;03/05/2023\n"
        "8;?;15/12/2022;WindCo;1;SO;?\n"
    )
    (path / "areas.csv").write_text("code,rural\nne,yes\nso,no\nwe,yes\n")
    (path / "data_dictionary.csv").write_text(
        "file,column,description,unit\nunits.csv,k,Turbine identifier,\n"
        "units.csv,arr,Delivery date,\nunits.csv,L,Blade span,m\n"
        "units.csv,firm,Supplier,\nunits.csv,P,Power output,MW\n"
        "units.csv,zone,\"Region, coded (NE North, SO South, WE West)\",\n"
        "units.csv,built,Date installed,\nareas.csv,code,Region code,\n"
        "areas.csv,rural,Rural status,\n"
    )
    return [str(path / f) for f in ("areas.csv", "data_dictionary.csv", "units.csv")]


class TableTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.files = fixtures(Path(directory.name))

    def check(self, objective, keys, expected=None, *, join=False):
        paths = self.files if join else self.files[1:]
        objective += DATES
        _, settings = build_data_card(objective, paths)
        plan = make_table_request(objective, paths, settings)
        code = plan.program(json.dumps(keys.split())) if plan else None
        if expected is None:
            self.assertIsNone(code)
        else:
            self.assertIsNotNone(code, objective)
            self.assertAlmostEqual(_execute_answer(code, paths, Clock(), settings), expected)

    def test_explicit_statistical_conventions(self):
        for statistic, expected in (
            ("75th percentile", 8.5), ("sample variance", 40 / 3),
            ("population standard deviation", math.sqrt(10)), ("standard deviation", None),
            ("102nd percentile", None), ("weighted average", None),
        ):
            with self.subTest(statistic=statistic):
                self.check(f"What is the {statistic} of the power output over all turbines?", "P", expected)

    def test_rank_and_group_filters(self):
        self.check("Rank the region values by the mean power output, from highest (rank 1) to lowest. "
                   "What is the rank of the North region?", "P zone", 3)
        self.check("Compute the total power output for each region. Consider only the turbines with "
                   "a delivery date in April 2023. What is the largest of these values?", "P zone arr", 8)

    def test_lookup_groups_require_verified_join_and_correct_direction(self):
        text = ("Group the turbines by the rural status of their region and compute the mean power "
                "output per group. What is the smallest value?")
        self.check(text, "P rural", join=True)
        normalized = text + " areas.csv writes the region key in lower case."
        self.check(normalized, "P rural", 14 / 3, join=True)
        self.check(normalized, "rural P", join=True)

    def test_derived_values(self):
        self.check("Consider the number of days between the date installed and the delivery date. "
                   "What is its average over the turbines?", "arr built", 4)
        self.check("Consider the efficiency (the power output divided by the blade span). "
                   "What is its average over the turbines?", "P L", 7 / 3)

    def test_dates_categories_and_missing_events(self):
        self.check("Among the turbines whose supplier is 'WindCo', what fraction (between 0 and 1) "
                   "have a delivery date on or after April 3, 2023?", "firm arr", 2 / 3)
        self.check("Among the turbines with a blade span of at most 2 m, what percentage belong "
                   "to the North region?", "L zone", 25)
        self.check("How many turbines installed in 2023 are there?", "built", 4)

    def test_incomplete_or_incompatible_bindings(self):
        question = ("Among the turbines whose supplier is 'WindCo', what fraction (between 0 and 1) "
                    "have a delivery date on or after April 3, 2023?")
        for keys in ("firm", "firm k", "firm P", "firm built", "arr firm", "firm firm"):
            with self.subTest(keys=keys):
                self.check(question, keys)

    def test_refuse_unsupported_conventions_and_partial_conditions(self):
        self.check("Rank the region values by the mean power output, from highest (rank 1) to lowest. "
                   "Use dense ranks. What is the rank of the North region?", "P zone")
        self.check("How many turbines have a blade span of at least 12 m in summer?", "L")
        self.check("How many turbines were installed after February 30, 2023?", "built")
        self.check("What is the sample variance of the power output (population) over all turbines?", "P")
        self.check("What is the variance of the power output (population, dividing by n-1) "
                   "over all turbines?", "P")
        self.check("What is the 75th percentile of the power output (linear interpolation or nearest) "
                   "over all turbines?", "P")
        self.check("Keep turbines with a blade span of at least 3. What is the population variance "
                   "of the power output over all turbines?", "P")
