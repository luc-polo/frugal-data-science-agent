"""Exercise date handling through the same subprocess as generated programs."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_core.executor import execute_program
from agent_core.profiler import build_data_card


class DateNormalizationTests(unittest.TestCase):
    def run_program(self, files, code, objective="Dates use DD/MM/YYYY."):
        with TemporaryDirectory() as folder:
            paths = []
            for name, contents in files.items():
                path = Path(folder) / name
                path.write_text(contents, encoding="utf-8")
                paths.append(str(path))
            _, settings = build_data_card(objective, paths)
            result = execute_program(code, paths, csv_settings=settings)
            self.assertTrue(result.ok, result.error)
            return result.value

    def test_mixed_date_operations_and_missing_values(self):
        body = "placed,sent,birth\n25/12/2024,27/12/2024,09/04/1999\n?,?,?\n"
        code = """
df = tables['orders.csv']
assert df.iloc[1].isna().all()
assert df['placed'].dt.year.iloc[0] == 2024
assert df['sent'].str.contains('12/2024').iloc[0]
RESULT = int(df['birth'].str[:4].iloc[0])
"""
        self.assertEqual(self.run_program({"orders.csv": body}, code), 1999)

    def test_same_column_name_in_two_files(self):
        body = "id,date\n1,25/12/2024\n"
        code = """
orders = tables['orders.csv']
payments = tables['payments.csv']
date_text = orders['date']
assert date_text.str.endswith('/2024').all()
RESULT = payments.date.dt.month.iloc[0]
"""
        self.assertEqual(self.run_program({"orders.csv": body, "payments.csv": body}, code), 12)

    def test_ambiguous_and_invalid_dates_preserve_original_values(self):
        body = "id,ambiguous,invalid\n1,03/04/2024,2024-02-29\n2,04/05/2024,2023-02-29\n"
        code = """
df = tables['events.csv']
assert df['ambiguous'].iloc[0] == '03/04/2024'
assert df['invalid'].iloc[1] == '2023-02-29'
RESULT = len(df)
"""
        self.assertEqual(self.run_program({"events.csv": body}, code, objective=""), 2)

    def test_explicit_string_parser_and_timestamp(self):
        body = "id,day,event\n1,25/12/2024,2024-12-25T13:45:00\n"
        code = """
from datetime import datetime
df = tables['events.csv']
day = datetime.strptime(df['day'].iloc[0], '%d/%m/%Y')
RESULT = (df['event'].iloc[0] - day).total_seconds() / 60
"""
        self.assertEqual(self.run_program({"events.csv": body}, code), 825)
