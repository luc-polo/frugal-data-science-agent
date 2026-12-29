import unittest

from agent_core.calculation_rules import solve_rule


class WordCalculationTests(unittest.TestCase):
    def assert_answer(self, objective, expected):
        result = solve_rule(objective, [])
        self.assertIsNotNone(result, objective)
        self.assertAlmostEqual(result[0], expected)

    def test_one_bonus_per_employee(self):
        self.assert_answer(
            "A company employs 6 people, each working 30 hours a week at 12.50 euros an hour. "
            "2 of them cycle to work. Over 3 weeks, each employee also receives a one-off "
            "bonus of 75 euros. What is the total paid out over the 3 weeks, in euros?",
            7200,
        )
        self.assert_answer(
            "A company employs 4 people, each working 35 hours per week at 16.50 euros per hour. "
            "Over 2 weeks, each employee also receives a one-off bonus of 100 euros. "
            "What is the total paid out over the 2 weeks, in euros? Round to 2 decimals.",
            5020,
        )

    def test_requested_variable_and_implicit_coefficients(self):
        self.assert_answer("Solve the system 2x + 3y = 23 and 4x - y = 11. What is the value of y?", 5)
        self.assert_answer("Solve the system x - 2y = -5 and 3x + y = 13. What is the value of x?", 3)
        self.assert_answer("Solve -a + 2b = 5; b + 0.5a = 3.5. Find b.", 3)

    def test_conversion_in_both_directions(self):
        conversion = "1 foot = 0.3048 m. "
        self.assert_answer(conversion + "Convert 37 feet to metres. Round to 2 decimals.", 11.28)
        self.assert_answer(conversion + "Convert 2.5 metres to feet. Round to 3 decimals.", 8.202)
        self.assert_answer("Convert 15 pounds to kg using 2 lb = 0.9072 kilograms.", 6.804)

    def test_probability_given_a_positive_result(self):
        question = (
            "4% of cases have a defect. A test detects it in 90% of the cases that have it, "
            "and wrongly flags 5% of the cases that do not. A case tests positive. "
            "What is the probability, in percent, that it really has a defect? Round to 2 decimals."
        )
        # Per 1,000 cases, 36 true positives and 48 false positives.
        self.assert_answer(question, 42.86)
        # Of the 916 negative results, four are false negatives.
        self.assert_answer(question.replace("positive", "negative"), 0.44)
        impossible = question.replace("90%", "0%").replace("5%", "0%")
        self.assertIsNone(solve_rule(impossible, []))
        self.assertIsNone(solve_rule(question.replace("90%", "110%"), []))
        self.assertIsNone(solve_rule(question.replace("really has", "does not have"), []))

    def test_abstain_without_a_unique_solution_or_matching_units(self):
        for objective in (
            "Solve the system 2x + 3y = 7 and 4x + 6y = 14. What is the value of x?",
            "Solve the system x + y = 7 and x + z = 14. What is the value of x?",
            "1 foot = 0.3048 m. Convert 37 feet to kilograms.",
            "0 feet = 0.3048 m. Convert 37 feet to metres.",
            "4 workers each work 10 hours per week at 8 dollars per hour. "
            "For 2 weeks, each worker gets a one-time bonus of 10 euros. What is the total payroll?",
        ):
            with self.subTest(objective=objective):
                self.assertIsNone(solve_rule(objective, []))
