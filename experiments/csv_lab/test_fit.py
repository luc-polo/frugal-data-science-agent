"""Out-of-domain fixtures exercise the real CSV loader and subprocess with fake LLM replies."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent import _execute_answer
from agent_core.profiler import build_data_card
from dsh import Clock
from experiments.csv_lab.fit import make_fit_request


LINEAR = (
    "Fit an ordinary least-squares linear regression with an intercept of the power output "
    "on the blade span and wind speed, using the turbines of train.csv with a year installed "
    "of 2022 or later. Do not use the column described as \"Invoice after production\": "
    "it is recorded after the outcome. Missing values are written '?'; leave out the "
    "training rows with a missing value in these columns. Both files use ';' to separate "
    "columns and a comma as the decimal mark. What is the predicted power output for "
    "the turbine 491 of test.csv? Report it with 2 decimals."
)
PREDICTORS = '["E1", "kZ"]'


def turbine_files(path: Path) -> list[str]:
    # Power = 5 + 2 * span + 3 * speed. A pre-cutoff outlier, missing predictor,
    # missing irrelevant fields and reordered test columns distinguish common errors.
    (path / "train.csv").write_text(
        "kZ;I;A7;E1;YY;B\n"
        "5;37;10;1,5 m;2021;-999\n"
        "5;?;11;1,5 m;2022;23\n"
        "3;?;12;2,5 m;2023;19\n"
        "7;52;13;3,5 m;2024;33\n"
        "9;32;14;?;2025;444\n"
    )
    (path / "test.csv").write_text(
        "E1;YY;A7;kZ;I\n3,5 m;2025;492;1;61\n7,5 m;2020;491;2;?\n"
    )
    schema = {"kZ": "Wind speed", "I": "Invoice after production", "A7": "Machine identifier",
              "E1": "Blade span", "YY": "Year installed", "B": "Power output"}
    dictionary = "".join(
        f"{file},{col},{desc},\n"
        for file in ("train.csv", "test.csv")
        for col, desc in schema.items() if col != "B" or file == "train.csv"
    )
    (path / "data_dictionary.csv").write_text("file,column,description,unit\n" + dictionary)
    return [str(path / name) for name in ("test.csv", "data_dictionary.csv", "train.csv")]


class FitTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.files = turbine_files(self.path)

    def plan(self, objective, reply=PREDICTORS):
        _, self.settings = build_data_card(objective, self.files)
        request = make_fit_request(objective, self.files, self.settings)
        return request.program(reply) if request else None

    def test_linear_filtered_by_year_and_identifier(self):
        program = self.plan(LINEAR)
        self.assertIsNotNone(program)
        self.assertAlmostEqual(_execute_answer(program, self.files, Clock(), self.settings), 26)

    def test_reject_unsafe_or_incomplete_predictors(self):
        self.assertIsNotNone(self.plan(LINEAR))
        for reply in ('["E1", "I"]', '["E1", "B"]', '["E1", "A7"]', '["E1", "E1"]',
                      '["kZ"]', '["E1", "invented"]', '["E1", 1]', 'RESULT = -1', ''):
            with self.subTest(reply=reply):
                self.assertIsNone(self.plan(LINEAR, reply))
        # A synonym with no literal match should never authorize an identifier.
        self.assertIsNone(self.plan(LINEAR.replace("blade span", "rotor width"), '["A7", "kZ"]'))

    def test_decline_unsupported_models_and_filters(self):
        for objective in (
            LINEAR.replace("with an intercept", "without an intercept"),
            LINEAR.replace("with a year installed of 2022 or later", "except the largest three turbines"),
            LINEAR.replace("ordinary least-squares", "L2-regularized"),
            LINEAR.replace("power output", "year installed"),
            LINEAR.replace("What is", "Only use training rows with a blade span above 7 m. What is"),
        ):
            with self.subTest(objective=objective):
                self.assertIsNone(self.plan(objective))

    def test_logistic_probability_counts(self):
        # Rates are 0.25 and 0.75. Swapped labels or a hard-coded 0.5 cutoff fail.
        (self.path / "train.csv").write_text(
            "pkg,temp,flag\n1,0,N\n2,0,Y\n3,0,N\n4,0,N\n5,1,N\n6,1,Y\n7,1,Y\n8,1,Y\n"
        )
        (self.path / "test.csv").write_text("pkg,temp\n21,0\n22,1\n23,2\n")
        (self.path / "data_dictionary.csv").write_text(
            "file,column,description,unit\ntrain.csv,pkg,Package identifier,\n"
            "train.csv,temp,Temperature,C\ntrain.csv,flag,Damage (Y/N),\n"
            "test.csv,pkg,Package identifier,\ntest.csv,temp,Temperature,C\n"
        )
        objective = (
            "Fit a logistic regression without regularisation, with an intercept, of damage "
            "(Y = 1, N = 0) on the temperature, using the packages of train.csv. "
            "How many packages of test.csv have a predicted probability of damage of at least "
            "0.8? Answer with an integer."
        )
        program = self.plan(objective, '["temp"]')
        self.assertIsNotNone(program)
        self.assertEqual(_execute_answer(program, self.files, Clock(), self.settings), 1)
