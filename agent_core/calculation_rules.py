"""Solve recognised calculations directly. Return None to use the normal LLM route."""

from __future__ import annotations

import math
import operator
import re
import statistics
from datetime import date, datetime, timedelta
from fractions import Fraction

from dsh import calculator


_DECIMAL = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_NUM = rf"[+-]?{_DECIMAL}(?:e[+-]?[0-9]+)?"
_LIST = rf"(?<![\w.]){_NUM}(?: *, *{_NUM})+(?:,? and {_NUM})?(?!\w)"
_DATE = (
    r"(?:\d{4}-\d{2}-\d{2}|\d{1,2} [a-z]+ \d{4}|"
    r"[a-z]+ \d{1,2},? \d{4})"
)
_CURRENCY = r"(?:euros?|dollars?|pounds?|eur|usd|gbp)"
_PRECISION = re.compile(
    r"(?:,? |(?<=[.!?]))(?:round(?:ed)? (?:(?:your|the) answer )?to|"
    r"give (?:the answer )?rounded to|report (?:it|the answer) with)"
    r" (\d+) decimals?(?: places?)?[.?!]?$"
)
_INTEGER = re.compile(
    r"\s*(?:give a whole number|the answer is an integer|"
    r"answer with an integer)\.?$"
)


def _arithmetic(text: str) -> float | None:
    match = re.fullmatch(
        r"(?:compute|calculate|evaluate|what is|find the value of) (.+)", text
    )
    if match is None:
        return None

    expression = match[1]
    special = re.fullmatch(rf"(?:the )?base[- ](\d+) logarithm of ({_NUM})", expression)
    if special:
        return math.log(float(special[2]), int(special[1]))
    special = re.fullmatch(rf"(?:the )?natural logarithm of ({_NUM})", expression)
    if special:
        return math.log(float(special[1]))
    special = re.fullmatch(rf"(?:the )?(square|cube) root of ({_NUM})", expression)
    if special:
        value = float(special[2])
        return math.sqrt(value) if special[1] == "square" else math.cbrt(value)
    special = re.fullmatch(
        rf"({_NUM}) raised to the power (?:of )?({_NUM})(?:\s*/\s*({_NUM}))?", expression
    )
    if special:
        denominator = float(special[3]) if special[3] else 1.0
        return math.pow(float(special[1]), float(special[2]) / denominator)

    for phrase, symbol in (
        (" plus ", "+"), (" minus ", "-"), (" multiplied by ", "*"),
        (" times ", "*"), (" divided by ", "/"), ("^", "**"),
    ):
        expression = expression.replace(phrase, symbol)
    if (
        len(expression) <= 120
        and expression.count("**") <= 1
        and re.fullmatch(r"(?:[0-9.e+\-*/×÷() ]|pi|sqrt|log|exp|abs)+", expression)
    ):
        return calculator(expression)
    return None


def _statistics(text: str) -> float | None:
    question = re.split(r"(?<=[.!?])\s+", text)[-1]
    lists = re.findall(_LIST, text)
    if len(lists) == 1:
        # Keep the query separate from its data, including inline lists.
        question = question.replace(lists[0], "#").replace("[#]", "#")
    summary = re.fullmatch(
        r"(?:what is|compute|calculate|find) (?:(?:the|their) )?(.+?)"
        r"(?: (?:of|for) #)?(?: \(divide by (n(?: *- *1)?)\))?", question
    )
    measure = summary[1] if summary else None
    if summary and summary[2]:
        kind = "sample" if "-" in summary[2] else "population"
        if measure in {"variance", "standard deviation"}:
            measure = f"{kind} {measure}"
        elif not measure.startswith(kind + " "):
            return None
    if measure in {"weighted mean", "weighted average", "weighted mean of the marks"}:
        pairs = re.findall(
            rf"({_NUM})\s+in [^,()]+\((?:coefficient|weight) ({_NUM})\)", text
        )
        if len(pairs) >= 2 and len(pairs) == text.count("("):
            values, weights = zip(*((float(x), float(w)) for x, w in pairs))
            return statistics.fmean(values, weights)

    # A mixed-format list can yield a plausible but incomplete sequence.
    if len(lists) != 1 or re.search(r"\d,\d{3}\b", lists[0]):
        return None
    if re.search(r"\d */ *\d|\b(?:missing|nan|n/a|null)\b", text):
        return None
    values = [float(value) for value in re.findall(_NUM, lists[0])]
    comparisons = re.findall(
        rf"\b(greater than or equal to|less than or equal to|at least|at most|"
        rf"above|below|greater than|less than|equal to) ({_NUM})", question
    )
    if len(comparisons) == 1 and re.search(r"\b(how many|count)\b", question):
        comparator, threshold = comparisons[0]
        if re.search(r"\b(?:not|except|excluding)\b", question):
            return None
        compare_func = {
            "greater than or equal to": operator.ge, "at least": operator.ge,
            "less than or equal to": operator.le, "at most": operator.le,
            "above": operator.gt, "greater than": operator.gt,
            "below": operator.lt, "less than": operator.lt, "equal to": operator.eq,
        }[comparator]
        return sum(compare_func(value, float(threshold)) for value in values)
    for description, operation in (
        ("population standard deviation", statistics.pstdev),
        ("sample standard deviation", statistics.stdev),
        ("population variance", statistics.pvariance),
        ("sample variance", statistics.variance),
        ("geometric mean", statistics.geometric_mean),
        ("median", statistics.median),
        ("minimum", min),
        ("maximum", max),
        ("total", math.fsum),
        ("sum", math.fsum),
        ("range", lambda seq: max(seq) - min(seq)),
    ):
        if measure == description:
            return operation(values)
    if measure in {"mean", "average", "arithmetic mean"}:
        return statistics.fmean(values)
    return None


def _parse_date(text: str) -> date:
    if text[:4].isdigit():
        return date.fromisoformat(text)
    format_string = "%d %B %Y" if text[0].isdigit() else "%B %d %Y"
    return datetime.strptime(text.replace(",", ""), format_string).date()


def _dates(text: str) -> float | None:
    if re.search(r"\b(?:day of the week|weekday)\b", text):
        match = re.search(_DATE, text)
        if match and re.search(r"monday\s*=\s*1\b", text) and re.search(
            r"sunday\s*=\s*7\b", text
        ):
            return _parse_date(match[0]).isoweekday()
    match = re.search(rf"\b(\d+) days? (after|before) ({_DATE})", text)
    if match and "yyyymmdd" in text:
        days = int(match[1]) if match[2] == "after" else -int(match[1])
        answer = _parse_date(match[3]) + timedelta(days=days)
        return answer.year * 10_000 + answer.month * 100 + answer.day
    if "how many days" in text:
        match = re.search(rf"\b(from|between) ({_DATE}) (?:to|and) ({_DATE})", text)
        if match and not re.search(r"\b(?:inclusive|business|working)\b", text):
            days = (_parse_date(match[3]) - _parse_date(match[2])).days
            return abs(days) if match[1] == "between" else days
    return None


def _integers(text: str) -> float | None:
    match = re.fullmatch(
        r"how many ordered (?:arrangements|selections|lists) of (\d+) \w+ "
        r"(?:can be made )?from (\d+) distinct \w+", text
    )
    if match and int(match[2]) <= 500:
        return math.perm(int(match[2]), int(match[1]))
    match = re.fullmatch(
        r"in how many ways can a (?:team|group|committee) of (\d+) "
        r"be chosen from (\d+) \w+ \(order does not matter\)", text
    )
    if match and int(match[2]) <= 500:
        return math.comb(int(match[2]), int(match[1]))
    match = re.fullmatch(
        r"(?:what is|find|compute) (?:the )?(greatest common divisor|least common multiple) "
        r"of (\d+) and (\d+)", text
    )
    if match:
        operation = math.gcd if match[1] == "greatest common divisor" else math.lcm
        return operation(int(match[2]), int(match[3]))
    if re.search(r"\btogether\b.*?\bnext \w+ together\b", text):
        periods = re.findall(r"\bevery (\d+) (minutes?|hours?|days?|seconds?)", text)
        output_unit = re.search(r"\bhow many (minutes?|hours?|days?|seconds?)", text)
        if output_unit and len(periods) == 2:
            if all(unit.rstrip("s") == output_unit[1].rstrip("s") for _, unit in periods):
                return math.lcm(*(int(period) for period, _ in periods))
    return None


def _growth(text: str) -> float | None:
    if not re.search(r"\b(?:compound interest|interest reinvested)\b", text):
        return None
    if text.count("%") != 1 or re.search(r"\b(?:monthly|quarterly|daily|semi[- ]?annually)\b", text):
        return None
    amounts = [float(value) for value in re.findall(rf"({_NUM}) {_CURRENCY}\b", text)]
    rate = re.search(rf"({_NUM})% (?:compound interest )?per year", text)
    if not amounts or not rate:
        return None
    factor = 1 + float(rate[1]) / 100
    years = re.search(r"\bafter (\d+) years?\b", text)
    if len(amounts) == 1 and years and 0 < factor:
        balance = amounts[0] * factor ** int(years[1])
        if re.search(r"\b(?:how much|what (?:is|was)(?: the)?)(?: total)? interest\b", text):
            return balance - amounts[0]
        return balance
    if (
        len(amounts) == 2
        and "how many full years" in text
        and "reach at least" in text
        and 0 < amounts[0] < amounts[1]
        and factor > 1
    ):
        exact_years = math.log(amounts[1] / amounts[0], factor)
        nearest_year = round(exact_years)
        return (
            nearest_year if math.isclose(exact_years, nearest_year, rel_tol=1e-12)
            else math.ceil(exact_years)
        )
    return None


def _percentages(text: str) -> float | None:
    if re.search(r"\b(?:before|excluding) vat\b", text):
        match = re.search(rf"({_NUM}) {_CURRENCY} includes vat at ({_NUM})%", text)
        if match:
            return float(match[1]) / (1 + float(match[2]) / 100)
    if "original price" in text:
        match = re.search(
            rf"({_NUM}) {_CURRENCY} (?:once|after) an? ({_NUM})% (increase|decrease|discount)", text
        )
        if match and text.count("%") == 1:
            change = float(match[2]) / 100
            return float(match[1]) / (1 + change if match[3] == "increase" else 1 - change)
    if "overall percentage change" in text:
        changes = re.findall(
            rf"\b(rises|falls|increases|decreases|grows|drops) by ({_NUM})%", text
        )
        if len(changes) >= 2 and len(changes) == text.count("%"):
            increase = {"rises", "increases", "grows"}
            return 100 * (
                math.prod(
                    1 + (1 if direction in increase else -1) * float(rate) / 100
                    for direction, rate in changes
                ) - 1
            )
    match = re.fullmatch(rf"(?:what is|compute|calculate) ({_NUM})(?:%| percent) of ({_NUM})", text)
    if match:
        return float(match[1]) * float(match[2]) / 100
    match = re.fullmatch(rf"what percent(?:age)? of ({_NUM}) is ({_NUM})", text)
    if match:
        return 100 * float(match[2]) / float(match[1])
    match = re.fullmatch(
        rf"(?:what is|compute|calculate) the percentage change from ({_NUM}) to ({_NUM})", text
    )
    if match and float(match[1]) > 0:
        return 100 * (float(match[2]) / float(match[1]) - 1)
    return None


def _expected_value(text: str) -> float | None:
    if not re.search(r"\bexpected (?:gain|payout|value|return)\b", text):
        return None
    if re.search(r"\b(?:lose|loses|losing|loss|costs?|fee|penalty)\b", text):
        return None
    pairs = re.findall(rf"({_NUM}) {_CURRENCY} with probability ({_NUM})%", text)
    currency_amounts = re.findall(rf"{_NUM} {_CURRENCY}\b", text)
    if len(pairs) > 1 and len(pairs) == text.count("%") == len(currency_amounts):
        payouts, probabilities = zip(*((float(x), float(w)) for x, w in pairs))
        if all(0 <= p <= 100 for p in probabilities) and math.isclose(sum(probabilities), 100):
            return sum(x * p for x, p in zip(payouts, probabilities)) / 100
    return None


def _conditional_probability(text: str) -> float | None:
    """Apply Bayes' rule when the question asks about the original condition."""
    match = re.fullmatch(
        rf"(?P<prior>{_NUM})% of (?P<group>\w+) have (?P<condition>[^.?!]+)\. "
        rf"(?:a|the) test detects it in (?P<hit>{_NUM})% of (?:the )?(?P=group) that have it,? "
        rf"and (?:wrongly|incorrectly|falsely) flags (?P<false_alarm>{_NUM})% of "
        r"(?:the )?(?P=group) that do not\. (?:an?|one) \w+ tests (?P<result>positive|negative)\. "
        r"what is the probability(?:,? in percent,?| \(in %\)) that it "
        r"(?:really |actually )?has (?P=condition)",
        text,
    )
    if not match:
        return None
    prior, hit, false_alarm = (float(match[key]) / 100 for key in ("prior", "hit", "false_alarm"))
    if not all(0 <= p <= 1 for p in (prior, hit, false_alarm)):
        return None
    if match["result"] == "negative":
        hit, false_alarm = 1 - hit, 1 - false_alarm
    joint = prior * hit
    evidence = joint + (1 - prior) * false_alarm
    return 100 * joint / evidence if evidence else None


def _payroll(text: str) -> float | None:
    """A one-off bonus is paid per employee, outside the weekly multiplier."""
    match = re.fullmatch(
        r"(?:[\w ]+ (?:employs|has) )?(?P<count>\d+) (?:people|employees|workers),? each (?:works?|working) "
        rf"(?P<hours>{_NUM}) hours? (?:a|per) week at (?P<rate>{_NUM}) (?P<currency>{_CURRENCY}) "
        r"(?:an|per) hour\. (?:\d+ of them (?:walk|cycle|drive|commute) [a-z ]+\. )?"
        r"(?:over|for) (?P<weeks>\d+) weeks?, each (?:employee|worker) (?:also )?(?:receives|gets) a "
        rf"one[- ](?:off|time) bonus of (?P<bonus>{_NUM}) (?P=currency)\. "
        r"what is the total (?:paid out|payroll)(?: (?:over|for) (?:the )?(?P=weeks) weeks?)?"
        r"(?:,? in (?P=currency))?",
        text,
    )
    if not match:
        return None
    weekly_pay = float(match["hours"]) * float(match["rate"])
    return int(match["count"]) * (weekly_pay * int(match["weeks"]) + float(match["bonus"]))


def _linear_system(text: str) -> float | None:
    """Solve two linear equations, allowing signed or implicit coefficients."""
    system = re.fullmatch(
        r"solve (?:the system:? )?([^,;]+?)(?: and |[,;] )([^,;]+)\. "
        r"(?:what is|find) (?:the value of )?([a-z])",
        text,
    )
    if not system:
        return None

    equations = []
    for equation in system[1], system[2]:
        terms = re.fullmatch(
            rf"([+-]?{_DECIMAL}?)([a-z])([+-]{_DECIMAL}?)([a-z])=([+-]?{_DECIMAL})",
            equation.replace(" ", ""),
        )
        if not terms or terms[2] == terms[4]:
            return None
        coefficients = {}
        for number, name in ((terms[1], terms[2]), (terms[3], terms[4])):
            coefficients[name] = Fraction(number + "1" if number in ("", "-", "+") else number)
        equations.append((coefficients, Fraction(terms[5])))

    (first, c), (second, f) = equations
    target = system[3]
    if first.keys() != second.keys() or target not in first:
        return None
    (other,) = first.keys() - {target}
    determinant = first[target] * second[other] - second[target] * first[other]
    if not determinant:
        return None
    return float((c * second[other] - f * first[other]) / determinant)


_UNIT_NAMES = {
    alias: group.split()[0]
    for group in (
        "ft foot feet", "in inch inches", "yd yard yards", "mi mile miles",
        "m meter meters metre metres", "km kilometer kilometers kilometre kilometres",
        "cm centimeter centimeters centimetre centimetres",
        "mm millimeter millimeters millimetre millimetres",
        "kg kilogram kilograms", "g gram grams", "lb lbs pound pounds", "oz ounce ounces",
        "l litre litres liter liters", "ml millilitre millilitres milliliter milliliters",
        "gal gallon gallons", "h hour hours", "min minute minutes", "s second seconds",
    )
    for alias in group.split()
}


def _conversion(text: str) -> float | None:
    """Use the supplied equality in either direction, without assuming a rate."""
    quantity = rf"({_NUM}) ([a-z]+)"
    parts = re.split(r"[.,] (?:using |given )?| (?:using|given) ", text.removeprefix("given "))
    if len(parts) != 2:
        return None
    premise, request = parts if parts[1].startswith("convert ") else reversed(parts)
    rate = re.fullmatch(rf"{quantity} (?:=|equals) {quantity}", premise)
    query = re.fullmatch(rf"convert {quantity} (?:to|into) ([a-z]+)", request)
    if not rate or not query:
        return None
    left, right = _UNIT_NAMES.get(rate[2]), _UNIT_NAMES.get(rate[4])
    source, target = _UNIT_NAMES.get(query[2]), _UNIT_NAMES.get(query[3])
    a, b, amount = float(rate[1]), float(rate[3]), float(query[1])
    if not left or not right or left == right or not (0 < a < math.inf and 0 < b < math.inf):
        return None
    if (source, target) == (left, right):
        return amount * b / a
    if (source, target) == (right, left):
        return amount * a / b
    return None


_RULES = (
    _arithmetic, _statistics, _dates, _integers, _growth, _percentages, _expected_value,
    _conditional_probability, _payroll, _linear_system, _conversion,
)


def solve_rule(objective: str, file_paths: list[str]) -> tuple[float, str] | None:
    """Return a recognized calculation and rule name, or abstain."""
    if file_paths or not objective or len(objective) > 2000:
        return None
    text = " ".join(objective.lower().replace("−", "-").split())
    # A comma in a currency amount separates thousands. Keep list separators intact.
    text = re.sub(
        rf"(?<![\d.,])\d{{1,3}}(?:,\d{{3}})+(?:\.\d+)?(?= {_CURRENCY}\b)",
        lambda amount: amount[0].replace(",", ""),
        text,
    )
    precision = _PRECISION.search(text)
    text = _PRECISION.sub("", _INTEGER.sub("", text)).rstrip(".?!")

    for rule in _RULES:
        try:
            value = rule(text)
            if value is not None and math.isfinite(value):
                answer = round(float(value), int(precision[1])) if precision else float(value)
                return answer, rule.__name__.removeprefix("_")
        except (ArithmeticError, ValueError, TypeError):
            continue
    return None
