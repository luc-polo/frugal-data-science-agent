"""ML Arena DS-Harness (challenge 194) — PyTorch runtime (torch).

Upload this file alone as agent.py. It includes the DS-Harness helpers and
loads Qwen2.5-Coder-1.5B-Instruct from the platform cache. The agent applies
calculation rules, checks column selections for tables and regression,
and retries failed programs once.
"""

import ast
import csv
import json
import math
import operator
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from fractions import Fraction
from pathlib import Path


# Agent settings (agent_core/config.py)

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

# Seconds to reserve before the harness deadline.
SAFETY_MARGIN_S = 3

# Maximum number of tokens generated per model reply.
MAX_NEW_TOKENS = 512

# Maximum number of conversations per model batch.
LLM_BATCH_SIZE = 15

# Maximum number of generated programs running at the same time.
MAX_WORKERS = 3

EXECUTION_RESERVE_S = 12.0

# One targeted retry per failed program, within the original batch deadline.
MAX_RETRIES_PER_BATCH = 3
MIN_RETRY_BUDGET_S = 5.0
RETRY_EXECUTION_RESERVE_S = 2.5
RETRY_TOKEN_LIMIT = 256

# Maximum time in seconds for one generated program.
PROGRAM_TIMEOUT_S = 8.0


# DS-Harness model loader, numeric validation, Python runner and clock (dsh.py)

ALLOWED_MODELS = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "Qwen/Qwen3-1.7B",
)
DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# ============================================================================ LLM


class LLM:
    """A causal LM and its tokenizer, with one method: `chat`."""

    def __init__(self, model, tokenizer, device: str):
        self.model, self.tok, self.device = model, tokenizer, device
        # Qwen3 templates accept `enable_thinking`; thinking is OFF by default here:
        # thousands of thinking tokens per task do not fit in 40 s for 8 tasks.
        self.has_thinking_flag = "enable_thinking" in (tokenizer.chat_template or "")

    def chat(self, conversations: list[list[dict]], max_new_tokens: int = 512,
             temperature: float = 0.0, batch_size: int = 8, thinking: bool = False,
             max_time: float | None = None, stop: list[str] | None = None) -> list[str]:
        """One reply per conversation (a list of {"role", "content"} messages), in order.

        Greedy decoding when temperature == 0. `max_time` bounds the whole call in seconds:
        generation stops when it runs out (replies are cut, sub-batches not started come
        back as ""). A generate() call cannot be interrupted from outside, so this is how
        you keep it inside the 40 s of a solve() call. `stop`: strings that end a reply
        early (e.g. ["</call>"] to hand control back to your code after a tool call); the
        stop string stays at the end of the reply.
        """
        import torch

        kw = {"enable_thinking": thinking} if self.has_thinking_flag else {}
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)
                 for m in conversations]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding per sub-batch
        replies = [""] * len(texts)
        gen = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        if temperature > 0:
            gen.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen.update(do_sample=False)
        if stop:
            gen.update(stop_strings=list(stop), tokenizer=self.tok)
        t_end = None if max_time is None else time.monotonic() + max_time
        for k in range(0, len(order), batch_size):
            idx = order[k:k + batch_size]
            if t_end is not None:
                left = t_end - time.monotonic()
                if left <= 0.5:
                    break
                gen["max_time"] = left
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                out = self.model.generate(**enc, **gen)
            new = out[:, enc["input_ids"].shape[1]:]
            for i, text in zip(idx, self.tok.batch_decode(new, skip_special_tokens=True)):
                replies[i] = text
        return replies


def cached_revision(model_id: str) -> str | None:
    """The commit of `model_id` in the local HF cache, or None when it is not cached.

    The platform's upload scan refuses a `from_pretrained` without a pinned `revision`;
    pinning the cached snapshot satisfies it and loads exactly the platform's weights.
    On Colab a model not cached yet gives None: it is downloaded on first use."""
    from huggingface_hub import constants

    ref = os.path.join(constants.HF_HUB_CACHE, "models--" + model_id.replace("/", "--"), "refs", "main")
    if not os.path.exists(ref):
        return None
    with open(ref) as f:
        return f.read().strip()


def load_llm(model_id: str = DEFAULT_MODEL, device: str | None = None) -> LLM:
    """Load a chat model directly onto CUDA, MPS, or CPU, in that order by default."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if model_id not in ALLOWED_MODELS:
        raise ValueError(f"{model_id} is not mounted on the platform; choose one of {ALLOWED_MODELS}")
    if not device:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    revision = cached_revision(model_id)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"  # decoder-only models continue after the last token: pad on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                                 device_map=device)
    model.eval()
    return LLM(model, tok, device)


# ============================================================================ answers

_PLAIN = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


def to_number(x) -> float:
    """What the scorer accepts: an int or float (not bool, not NaN/inf), or a string that
    is a plain decimal number ("41.07", "-3", "1e-3"). "1,200", "12 kg", "about 3" raise."""
    if hasattr(x, "item") and not isinstance(x, (list, str)):  # numpy scalar
        x = x.item()
    if isinstance(x, bool):
        raise ValueError("a boolean is not a number")
    if isinstance(x, (int, float)):
        v = float(x)
    elif isinstance(x, str) and _PLAIN.match(x.strip()):
        v = float(x.strip())
    else:
        raise ValueError(f"not a plain number: {str(x)[:40]!r}")
    if not math.isfinite(v):
        raise ValueError(f"non-finite number {x!r}")
    return v


@dataclass
class ExecResult:
    ok: bool            # the code ran and defined RESULT
    value: object       # RESULT, as plain Python (numpy/pandas values converted)
    stdout: str         # what the code printed (truncated)
    error: str | None   # traceback tail, timeout or "no RESULT": send it back to the model
    seconds: float


_RUNNER = r"""
import json, sys, traceback
mem_limit_mb = int(sys.argv.pop(1))
if sys.platform.startswith("linux"):
    import resource
    memory_limit = mem_limit_mb << 20
    resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
ns = {"__name__": "__main__"}
try:
    exec(compile(open("solution.py").read(), "solution.py", "exec"), ns)
except BaseException:
    traceback.print_exc()
    sys.exit(1)
if "RESULT" not in ns:
    sys.stderr.write("NameError: the code must assign its answer to RESULT\n")
    sys.exit(1)
def plain(x):
    if hasattr(x, "tolist"):
        return plain(x.tolist())
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x
try:
    json.dump(plain(ns["RESULT"]), open("result.json", "w"), allow_nan=True)
except (TypeError, ValueError) as e:
    sys.stderr.write(f"TypeError: RESULT must be a number ({e})\n")
    sys.exit(1)
"""


def run_python(code: str, files: list[str] = (), timeout_s: float = 10.0,
               mem_limit_mb: int = 1024, max_output: int = 2000) -> ExecResult:
    """Run `code` in a fresh Python subprocess whose working directory holds the task's
    files (linked by their base name, so `pd.read_csv("loans.csv")` works). The code must
    assign its answer to RESULT. A cold Python + pandas start costs about 0.5-1 s."""
    t0 = time.monotonic()
    d = tempfile.mkdtemp(prefix="dsh_")
    try:
        for p in files:
            os.symlink(os.path.abspath(p), os.path.join(d, os.path.basename(p)))
        with open(os.path.join(d, "solution.py"), "w") as f:
            f.write(code)
        with open(os.path.join(d, "_runner.py"), "w") as f:
            f.write(_RUNNER)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")

        p = subprocess.Popen([sys.executable, "_runner.py", str(mem_limit_mb)], cwd=d, env=env, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             start_new_session=True)
        try:
            out, err = p.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, _ = p.communicate()
            return ExecResult(False, None, out[-max_output:], f"TimeoutError: over {timeout_s:.0f} s",
                              time.monotonic() - t0)
        if p.returncode != 0:
            return ExecResult(False, None, out[-max_output:], err[-max_output:] or f"exit {p.returncode}",
                              time.monotonic() - t0)
        with open(os.path.join(d, "result.json")) as f:
            value = json.load(f)
        return ExecResult(True, value, out[-max_output:], None, time.monotonic() - t0)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def file_preview(paths: list[str], max_lines: int = 6) -> str:
    """The first `max_lines` lines of each file, under its name."""
    parts = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            lines = [next(f, "") for _ in range(max_lines)]
        n = sum(1 for _ in open(p, encoding="utf-8"))
        parts.append(f"--- {os.path.basename(p)} ({n} lines) ---\n" + "".join(lines).rstrip())
    return "\n".join(parts)


# ============================================================================ time


class Clock:
    """A stopwatch against the time of one solve() call (40 s on the platform).
    A call that runs out of time ends your run: keep a margin."""

    def __init__(self, seconds: float = 40.0, margin: float = 6.0):
        self.t0, self.limit = time.monotonic(), seconds - margin

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def left(self) -> float:
        return self.limit - self.elapsed()


# Arithmetic calculator (dsh.py)

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
           ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {name: getattr(math, name) for name in (
    "sqrt", "exp", "log", "log10", "log2", "floor", "ceil", "factorial", "comb", "perm", "fabs")}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONSTS = {"pi": math.pi, "e": math.e}


def calculator(expr: str) -> float:
    """Evaluate an arithmetic expression: numbers, + - * / // % **, parentheses, pi, e and
    sqrt exp log log10 log2 floor ceil factorial comb perm fabs abs round min max.
    No names, attributes or imports. Raises ValueError on anything else."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(b) > 1000:
                raise ValueError("exponent too large")
            return _BINOPS[type(node.op)](a, b)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
            raise ValueError("'^' is not a power: use **")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            args = [ev(a) for a in node.args]
            if node.func.id == "factorial" and args and args[0] > 1000:
                raise ValueError("factorial argument too large")
            return _FUNCS[node.func.id](*args)
        raise ValueError(f"not allowed in a calculator expression: {ast.dump(node)[:60]}")

    expr = expr.strip().strip("`").replace("×", "*").replace("÷", "/").replace("−", "-")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"cannot parse {expr!r}: {e.msg}") from e
    return float(ev(tree))


# CSV helpers supplied to generated programs (agent_core/csv_helpers.py)

def _date_text_modes(code: str, columns: set[str]) -> dict[tuple[str | None, str], str]:
    """Find date columns that the recovered Python program needs as text."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return {}  # Let the runner report the original error.

    aliases = {}

    def reference(node):
        """Resolve tables['file.csv']['date'] and simple aliases to (file, column)."""
        if isinstance(node, ast.Name):
            return aliases.get(node.id, (None, None))
        if isinstance(node, ast.Subscript):
            if not isinstance(node.slice, ast.Constant):
                return reference(node.value)  # A row filter keeps the same table.
            if isinstance(node.value, ast.Name) and node.value.id == "tables":
                return node.slice.value, None
            return reference(node.value)[0], node.slice.value
        if isinstance(node, ast.Attribute):
            return reference(node.value)[0], node.attr  # df.date
        return None, None

    # Process statements in order in case a variable is reused for another table.
    nodes = [node for statement in tree.body for node in ast.walk(statement)]
    # Only a four-character slice starting at zero needs year-first text.
    year_slices = {
        node.value for node in nodes
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice)
        and ast.unparse(node.slice) in {":4", "0:4"}
    }
    modes = {}
    for node in nodes:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            aliases[node.targets[0].id] = reference(node.value)
        if isinstance(node, ast.Attribute) and node.attr == "str":
            name, column = reference(node.value)
            if column in columns:
                if node in year_slices:
                    modes.setdefault((name, column), "iso")
                else:
                    modes[name, column] = "raw"  # Other string operations take priority.
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "strptime" and node.args:
            for part in ast.walk(node.args[0]):
                name, column = reference(part)
                if column in columns:
                    modes[name, column] = "raw"
    return modes


def build_csv_helpers(csv_settings: dict, code: str = "") -> str:
    """Include CSV settings and the program's date exceptions in the runner."""
    columns = {col for settings in csv_settings.values() for col in settings.get("date_formats", {})}
    modes = _date_text_modes(code, columns) if columns else {}
    return f"_CSV_SETTINGS = {csv_settings!r}\n_DATE_TEXT = {modes!r}\n{_HELPERS}"


# The runner starts a fresh Python process, so it needs the helper's source.
_HELPERS = r"""
def read_table(name, **options):
    import pandas as pd

    defaults = dict(encoding="utf-8-sig", **_CSV_SETTINGS[name])
    defaults.update(options)
    deduplicate = defaults.pop("deduplicate", False)
    join = defaults.pop("join_key", {})
    date_formats = defaults.pop("date_formats", {})
    key = join.get("column")
    if key:
        # Keep both sides as text so pandas cannot discard significant zeros.
        defaults.setdefault("dtype", {key: "string"})
    df = pd.read_csv(name, **defaults)
    if deduplicate and not {"usecols", "index_col", "nrows"}.intersection(options):
        df = df.drop_duplicates(ignore_index=True)
    if name == "data_dictionary.csv" or "dtype" in options or "converters" in options:
        return df

    if key in df:
        if join.get("uppercase"):
            df[key] = df[key].str.upper()
        elif join.get("prefix"):
            df[key] = df[key].str.removeprefix(join["prefix"])
            if join["strip_zeros"]:
                df[key] = df[key].str.lstrip("0").replace("", "0")

    # Convert only when every nonmissing value is numeric with the same unit.
    for column in df.select_dtypes(include=["object", "string"]):
        if column == key or column in date_formats:
            continue
        text = (
            df[column].astype("string")
            .str.strip()
            .str.replace("−", "-", regex=False)
            .str.replace(r"(?<=\d)[ \u00a0\u202f]+(?=\d)", "", regex=True)
            .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
            .str.replace(r"^([+-]?)([$€£¥])\s*(.+)$", r"\1\3 \2", regex=True)
        )
        if options.get("thousands"):
            text = text.str.replace(options["thousands"], "", regex=False)
        parts = text.str.extract(
            r"^(?P<number>[+-]?(?:0|[1-9]\d*)(?:[.,]\d+)?(?:[eE][+-]?\d+)?)"
            r"\s*(?P<unit>[A-Za-z%$€£¥µμ°²³/]*)$"
        )
        if parts["unit"].nunique() != 1:
            continue
        numbers = parts["number"].str.replace(defaults.get("decimal", "."), ".", regex=False)
        converted = pd.to_numeric(numbers, errors="coerce")
        if converted.notna().equals(text.notna()):
            df[column] = converted.astype(float)

    # Parse each date column independently, preserving the original missing values.
    if "parse_dates" not in options:
        for column, fmt in date_formats.items():
            mode = _DATE_TEXT.get((name, column), _DATE_TEXT.get((None, column), "datetime"))
            if column not in df or mode == "raw":
                continue
            text = df[column].astype("string").str.strip()
            parsed = pd.to_datetime(text, format=fmt, errors="coerce")
            if parsed.notna().equals(text.notna()):
                if mode == "iso":
                    parsed = parsed.dt.strftime("%Y-%m-%d %H:%M:%S" if "%H" in fmt else "%Y-%m-%d")
                df[column] = parsed
    return df


tables = {name: read_table(name) for name in _CSV_SETTINGS}
"""


# Data card and CSV settings (agent_core/profiler.py)

POSSIBLE_SEPARATORS = ",;\t|"
DEFAULT_MARKERS = {"?", "-", "missing"}
MISSING_TOKENS = DEFAULT_MARKERS | {"", "na", "n/a", "null", "none"}
MISSING_DEFINITION = re.compile(r"\s+means (?:it was )?(?:not recorded|missing)\b", re.I)


def _detect_separator(text: str) -> str:
    """Detect a CSV separator from the first few lines."""
    sample = "\n".join(text.splitlines()[:10])

    try:
        #csv.Sniffer examines the sample and looks for a repeated separator.
        #csv.Sniffer` is a prebuilt utility from Python’s standard csv module. It uses hand-written heuristics, not machine learning.
        return csv.Sniffer().sniff(sample, delimiters=POSSIBLE_SEPARATORS).delimiter
    except csv.Error:
        # If automatic detection fails, use the separator seen most often in the header.
        header = sample.splitlines()[0] if sample else ""
        return max(POSSIBLE_SEPARATORS, key=header.count)


def _detect_decimal_format(values: list[str]) -> str:
    """Describe the decimal mark found in numeric-looking values."""

    #Creates a pattern matching values such as 12,50 or 12,50 €
    decimal_comma = re.compile(r"^[+-]?\d+,\d+(?:\s*[^\d].*)?$")
    decimal_point = re.compile(r"^[+-]?\d+\.\d+(?:\s*[^\d].*)?$")

    #Checks whether at least one complete value uses a decimal comma
    uses_comma = any(decimal_comma.fullmatch(value) for value in values)
    #Checks whether at least one uses a decimal point.
    uses_point = any(decimal_point.fullmatch(value) for value in values)

    if uses_comma and uses_point:
        return "mixed comma and point"
    if uses_comma:
        return "comma"
    if uses_point:
        return "point"
    return "not observed"


def _detect_date_format(values: set[str], objective: str) -> str | None:
    """Require one valid calendar format across all non-missing values."""
    if not values:
        return None
    sample = next(iter(values))
    if not re.fullmatch(r"(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})([ T]\d{2}:\d{2}(:\d{2})?)?", sample):
        return None

    fmt = "%Y-%m-%d"
    if "/" in sample:
        # A value like 03/04/2024 alone cannot tell us which part is the month.
        day_first = bool(re.search(r"DD/MM/YYYY|day/month/year", objective, re.I))
        month_first = bool(re.search(r"MM/DD/YYYY|month/day/year", objective, re.I))
        if day_first == month_first:
            return None
        fmt = "%d/%m/%Y" if day_first else "%m/%d/%Y"
    if len(sample) > 10:
        fmt += sample[10] + ("%H:%M" if len(sample) == 16 else "%H:%M:%S")

    try:
        if all(datetime.strptime(value, fmt).strftime(fmt) == value for value in values):
            return fmt
    except ValueError:
        return None
    return None


def _find_special_missing_rules(objective: str) -> list[str]:
    """Keep the original wording of missing-value rules for the prompt."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", objective)
        if MISSING_DEFINITION.search(sentence)
        or ("not recorded" in sentence.lower() and re.search(r"\d", sentence))
    ]


def _apply_missing_rules(rules: list[str], descriptions: dict, csv_settings: dict) -> None:
    """Apply a marker only when the rule identifies one file and column."""
    for rule in rules:
        definition = MISSING_DEFINITION.search(rule)
        if not definition:
            continue
        subject = rule[:definition.start()]
        # "The value -1 in the monthly rent column" or "A monthly rent of -1".
        match = re.fullmatch(r"(?:the )?value (.+?) in (?:the )?(.+?) column", subject, re.I)
        if match:
            marker, label = match.groups()
        else:
            match = re.fullmatch(r"(?:an? |the )?(.+) of (.+)", subject, re.I)
            if not match:
                continue
            label, marker = match.groups()

        label = label.strip("'\"` ").lower()
        matches = [key for key in descriptions if key[1].lower() == label]
        if not matches:
            # "Loan duration" can be described as "Duration of the loan".
            words = re.findall(r"[a-z0-9]+", label)
            if not words:
                continue
            matches = [
                key for key, description in descriptions.items()
                if all(re.search(rf"\b{word}(?:s|d|ed)?\b", description, re.I) for word in words)
            ]
        if len(matches) == 1:
            filename, column = matches[0]
            csv_settings[filename]["na_values"][column].append(marker.strip("'\"` "))


def _apply_join_rule(objective: str, tables: dict, csv_settings: dict) -> str | None:
    """Configure a join only if one column pair confirms the stated formatting rule."""
    if len(tables) != 2:
        return None

    lower = re.findall(
        r"\blower ?case in ([\w.-]+\.csv)|([\w.-]+\.csv) writes the [^.;]+? key in lower ?case",
        objective, re.I,
    )
    prefixes = re.findall(
        r"""\bIn ([\w.-]+\.csv),? the [^.;]+? key carries the prefix ['"]([^'"]+)['"]( and leading zeros)?""",
        objective, re.I,
    )
    if len(lower) + len(prefixes) != 1:
        return None
    if lower:
        source = lower[0][0] or lower[0][1]
        rule = {"uppercase": True}
    else:
        source, prefix, zeros = prefixes[0]
        rule = {"prefix": prefix, "strip_zeros": bool(zeros)}
    if source not in tables:
        return None
    other = next(name for name in tables if name != source)

    matches = []
    for column, values in tables[source].items():
        raw = set(values)
        if len(raw) < 2 or "" in raw or raw.intersection(csv_settings[source]["na_values"][column]):
            continue
        if lower:
            normalized = {value.upper() for value in raw}
        else:
            if not all(value.startswith(prefix) for value in raw):
                continue
            normalized = {value.removeprefix(prefix) for value in raw}
            if zeros:
                if not all(value.isdigit() for value in normalized):
                    continue
                normalized = {value.lstrip("0") or "0" for value in normalized}
        # Never collapse two different identifiers into one.
        if "" in normalized or len(normalized) != len(raw):
            continue

        for key, ids in tables[other].items():
            target = set(ids)
            if "" in target or target.intersection(csv_settings[other]["na_values"][key]):
                continue
            # Every transformed ID must exist, and one side must be a unique lookup.
            if not raw.isdisjoint(target) or not normalized.issubset(target):
                continue
            if len(target) == len(ids) or (len(raw) == len(values) and normalized == target):
                matches.append((column, key))

    if len(matches) != 1:
        return None
    column, key = matches[0]
    csv_settings[source]["join_key"] = {"column": column, **rule}
    csv_settings[other]["join_key"] = {"column": key}
    return (
        "Join keys in the preloaded tables are already normalized as strings. "
        f"Merge tables[{source!r}] on {column!r} with tables[{other!r}] on {key!r}."
    )


def build_data_card(objective: str, file_paths: list[str]) -> tuple[str, dict]:
    """Return the LLM's data card and the pandas settings for read_table().

    The function follows nine steps:

    1. Find ``data_dictionary.csv`` and keep its content unchanged.
    2. Inspect every other attached CSV file.
    3. Detect each file's separator, decimal convention and deduplication instructions.
    4. Report its dimensions and physical column names.
    5. Include its first two or three raw data rows.
    6. Identify observed placeholders and missing-value rules from the objective.
    7. Match each rule to a column using the data dictionary.
    8. Check the requested join key normalization against both files.
    9. Detect date formats after identifying missing values and join keys.
    """
    # Converts every path string into a Path object.
    paths = [Path(path) for path in file_paths]
    # Find the path of the dictionnary
    dictionary_path = next(
        (path for path in paths if path.name.lower() == "data_dictionary.csv"),
        None,
    )
    data_paths = [path for path in paths if path != dictionary_path]

    # Start constructing the card
    sections = ["DATA CARD"]
    special_missing_rules = _find_special_missing_rules(objective)
    # Only flag files explicitly named in a request to count each row once.
    deduplicate_files = re.findall(
        r"\b([\w.-]+\.csv)(?:\s+contains duplicated? rows(?:\s*\([^)]*\))?)?"
        r"\s*[:;]\s*(?:keep one copy of each|count each [^.;]+? once)\b",
        objective.lower(),
    )
    # A general declaration applies to all columns. Numeric rules below are column-specific.
    declared = re.findall(r"""\bMissing values are written ['"]([^'"]+)['"](?=[.;]|$)""", objective, re.I)
    csv_settings = {}
    descriptions = {}
    tables = {}

    # Iterate over all the data files in file_paths
    for path in data_paths:
        #Reads the complete file as text.
        text = path.read_text(encoding="utf-8-sig")
        #Calls our helper to detect ,, ;, tab, or |.
        separator = _detect_separator(text)

        # Parse the rows
        rows = list(csv.reader(text.splitlines(), delimiter=separator))
        # Removes completely empty rows.
        rows = [row for row in rows if any(cell.strip() for cell in row)]
        columns = rows[0] if rows else []
        data_rows = rows[1:]
        # Reuse these columns for join-key and date checks without rereading the file.
        if len(set(columns)) == len(columns) and all(len(row) == len(columns) for row in data_rows):
            tables[path.name] = dict(zip(columns, zip(*data_rows)))
        # Detect each format once for both the data card and read_table().
        values = [cell.strip() for row in data_rows for cell in row]
        decimal_format = _detect_decimal_format(values)
        observed = {value for value in values if value.lower() in MISSING_TOKENS}
        markers = sorted(DEFAULT_MARKERS | observed | set(declared))
        csv_settings[path.name] = {
            "deduplicate": path.name.lower() in deduplicate_files,
            "sep": separator,
            "decimal": "," if decimal_format == "comma" else ".",
            "na_values": {column: markers.copy() for column in columns},
        }
        for column in columns:
            descriptions[path.name, column] = ""

        missing_values = {value or "empty cell" for value in observed}
        missing_text = ", ".join(sorted(missing_values)) or "none observed"

        #Select sample rows
        raw_lines = [line for line in text.splitlines() if line.strip()]
        # Selects the first three data lines, excluding the header at position 0.
        sample_rows = raw_lines[1:4]
        separator_text = "\\t" if separator == "\t" else separator

        #Add the file description
        sections.extend(
            [
                "",
                f"File: {path.name}",
                f"Preloaded DataFrame: tables[{path.name!r}]",
                f"Shape: {len(data_rows)} rows × {len(columns)} columns",
                f'Separator: "{separator_text}"',
                f"Decimal format: {decimal_format}",
                f"Columns: {', '.join(columns)}",
                f"Observed missing token: {missing_text}",
                "Sample rows:",
                #The * unpacks each sample row as a separate list item
                *(sample_rows or ["(no data rows)"]),
            ]
        )

        if csv_settings[path.name]["deduplicate"]:
            sections.append("The shape and samples are raw. The preloaded table has exact duplicate rows removed.")

    if special_missing_rules:
        sections.extend(
            [
                "",
                "Special missing-value rules from objective:",
                *special_missing_rules,
            ]
        )

    # Add the dictionary to the card
    if dictionary_path is not None:
        dictionary = dictionary_path.read_text(encoding="utf-8-sig").rstrip("\n")
        separator = _detect_separator(dictionary) if dictionary else ","
        csv_settings[dictionary_path.name] = {
            "sep": separator, "decimal": ".", "na_values": sorted(DEFAULT_MARKERS)
        }
        for entry in csv.DictReader(dictionary.splitlines(), delimiter=separator):
            key = entry.get("file"), entry.get("column")
            if key in descriptions:
                descriptions[key] = entry.get("description") or ""
        sections.extend(
            [
                "",
                "Column names, descriptions, and units for attached datafiles:",
                dictionary,
            ]
        )
    else:
        sections.extend(["", "Data dictionary: not provided"])

    _apply_missing_rules(special_missing_rules, descriptions, csv_settings)
    if len(data_paths) == 2:
        join_note = _apply_join_rule(objective, tables, csv_settings)
        if join_note:
            sections.extend(["", join_note])

    for name, table in tables.items():
        settings = csv_settings[name]
        for column, cells in table.items():
            if column == settings.get("join_key", {}).get("column"):
                continue
            observed = {cell.strip() for cell in cells}.difference(settings["na_values"][column])
            fmt = _detect_date_format(observed, objective)
            if fmt:
                settings.setdefault("date_formats", {})[column] = fmt
    return "\n".join(sections), csv_settings


# Prompts (agent_core/prompts.py)

CALC_PROMPT = (
    "Write a short Python program that solves the objective.\n"
    "Return executable Python code only, without explanations or Markdown fences.\n"
    "Follow every detail stated in the objective, including any parsing, missing-value, "
    "deduplication, join, filter, leakage-exclusion, model, and rounding instructions.\n"
    "Assign the final answer as one finite numeric scalar to RESULT.\n"
    "Use standard Python, SymPy, or NumPy for calculations."
)

CSV_PROMPT = (
    "You solve one data-analysis objective by writing concise, executable Python. "
    "Return code only. Use the full attached files. The sample rows describe "
    "the format. Define RESULT as a single finite numeric scalar.\n"
    "The Python runner already defines tables, a dictionary of pandas DataFrames. "
    "Use df = tables['file.csv'] with the exact filename shown in the data card. "
    "Never redefine tables or call pd.read_csv(). Missing values are NaN. "
    "Columns with a consistent numeric unit are already converted to numbers. "
    "Percentages stay in percentage points.\n\n"
)

TABLE_STEPS = (
    "Use the dictionary to select the exact physical columns for each file. "
    "Apply the specified missing and deduplication rules to relevant columns. "
    "For joins, merge on explicit columns. Use keys marked as already normalized in the data card "
    "without changing them. Otherwise normalize the keys as requested. "
    "For dates, use pd.to_datetime with the stated date format. "
    "Apply filters before aggregation and round only the final answer."
)

FIT_STEPS = (
    "Use the dictionary to map features, target, filters and row identifiers "
    "to the exact physical columns. Select only the requested features in the same "
    "order for both files. Drop missing rows "
    "only for the necessary columns. Apply any training-row filter before fitting. "
    "Use LinearRegression() for OLS with intercept or "
    "LogisticRegression(penalty=None, max_iter=1500, tol=1e-9) for unregularized "
    "logistic regression with intercept. Map the positive target to 1 and the "
    "negative target to 0 according to the objective. For requested probabilities "
    "or counts, use predict_proba(X)[:, 1]. Round only the final answer."
)

SYSTEM_PROMPTS = {
    "calc": CALC_PROMPT,
    "table": CSV_PROMPT + TABLE_STEPS,
    "fit": CSV_PROMPT + FIT_STEPS,
}


def build_prompt(
    objective: str,
    route: str,
    data_card: str | None = None,
) -> list[dict[str, str]]:
    """Pair the route's instructions with the objective and any CSV data card."""
    if route not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown route: {route!r}")

    user_content = f"OBJECTIVE:\n{objective}"
    if route != "calc" and data_card:
        user_content += f"\n\n{data_card}"

    return [
        {"role": "system", "content": SYSTEM_PROMPTS[route]},
        {"role": "user", "content": user_content},
    ]


def _retry_hint(error: str, route: str) -> str:
    """Give the model one hint about the exception."""
    if route == "fit":
        if "intercept" in error:
            return "Use LinearRegression() with no arguments. It already fits an intercept."
        if "KeyError" in error:
            return "The target is in train only. Never select the target or drop missing targets on test."
        return (
            "Use only requested numeric predictors. First filter the training frame, "
            "then dropna on features + [target] together. Keep the same rows for X and y."
        )
    if "KeyError" in error or "IndexingError" in error:
        if route == "table":
            return (
                "Check which table owns each column. Merge first using left_on and right_on, "
                "then filter and aggregate on the merged frame."
            )
        return "Check key names before indexing."
    if "non-finite" in error or "NaN" in error:
        return "Check for empty filters. Keep numbers as floats. Use dropna on required columns only."
    if "str accessor" in error:
        return "The column is already numeric. Use it directly without .str."
    if "plain number" in error:
        return "A list is invalid. Reduce to the single statistic requested."
    return "Check types and variable definitions before using them."


def build_retry_prompt(messages: list[dict], code: str, error: str, route: str) -> list[dict]:
    """Append the recovered program and targeted execution feedback to the original prompt."""
    lines = error.strip().splitlines()
    exception = next(
        (line for line in reversed(lines) if re.match(r"^(?:\w+\.)*\w*(?:Error|Exception):", line)),
        lines[-1],
    )[:240]
    trace = re.findall(r'File "solution.py", line \d+[^\n]*\n\s*([^\n]+)', error)
    location = f"Failing line: {trace[-1][:200]}\n" if trace else ""
    instruction = (
        f"{location}Exception: {exception}\n{_retry_hint(exception, route)}\n"
        "Fix the program. Preserve the requested filters, calculation and rounding. "
        "Return the entire corrected Python program in under 12 lines. "
        "No comments, Markdown or explanation. End with RESULT = one number."
    )
    return [
        *messages,
        {"role": "assistant", "content": code},
        {"role": "user", "content": instruction},
    ]


# Program recovery and execution (agent_core/executor.py)

# A Python block can have explanatory text before or after it.
_PYTHON_BLOCK = re.compile(
    r"^[ \t]*```(?:python|py)?[ \t]*\r?\n"
    r"(.*?)(?:^[ \t]*```[ \t]*\r?$|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


def _strip_code_fence(reply: str) -> str:
    """Remove one surrounding Python Markdown fence when present."""
    code = reply.strip()
    lines = code.splitlines()

    if len(lines) < 2:
        return code

    opening = lines[0].strip().lower()
    closing = lines[-1].strip()
    if opening in {"```", "```py", "```python"} and closing == "```":
        return "\n".join(lines[1:-1]).strip()

    return code


def _recover_code(reply: str) -> str:
    """Try the full reply first, then any Python blocks inside it."""
    code = _strip_code_fence(reply)
    for candidate in [code, *_PYTHON_BLOCK.findall(reply)]:
        candidate = candidate.strip()
        try:
            tree = ast.parse(candidate)  # Check syntax without running the code.
        except (SyntaxError, ValueError):
            continue

        # Keep an existing RESULT assignment, even if the program also prints.
        if any(
            isinstance(node, ast.Name)
            and node.id == "RESULT"
            and isinstance(node.ctx, ast.Store)
            for node in ast.walk(tree)
        ):
            return candidate

        # Only replace a final print(value) with RESULT = value.
        if not tree.body or not isinstance(tree.body[-1], ast.Expr):
            continue
        call = tree.body[-1].value
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "print"
            and len(call.args) == 1
            and not isinstance(call.args[0], ast.Starred)
            and not call.keywords
        ):
            tree.body[-1] = ast.Assign(
                targets=[ast.Name(id="RESULT", ctx=ast.Store())],
                value=call.args[0],
            )
            return ast.unparse(ast.fix_missing_locations(tree))

    return code  # Let the runner report the original error.


def execute_program(
    reply: str,
    file_paths: list[str],
    timeout_s: float = PROGRAM_TIMEOUT_S,
    csv_settings: dict | None = None,
) -> ExecResult:
    """Execute one generated program beside its task files."""
    code = _recover_code(reply)
    if file_paths:
        if csv_settings is None:  # Standalone calls outside Agent.solve().
            _, csv_settings = build_data_card("", file_paths)
        code = build_csv_helpers(csv_settings, code) + "\n" + code
    return run_python(code, file_paths, timeout_s=timeout_s)


# Validation (agent_core/validation.py)

def validate_result(result: ExecResult) -> float:
    """Return a finite number or raise an error explaining the failure."""
    if not result.ok:
        raise ValueError(result.error or "The program failed")

    try:
        return to_number(result.value)
    except OverflowError as error:
        raise ValueError("RESULT is outside the finite float range") from error


# Deterministic calculation rules (agent_core/calculation_rules.py)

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


# Check model-selected column names against the CSV dictionary

IDENTIFIER = re.compile(r"\b(?:identifier|id)\b|^[\w ]+ number$", re.I)
_FENCE = re.compile(r"\s*```(?:json|python)?\s*(.*?)\s*```\s*", re.I | re.S)


def _column_words(text):
    return set(re.findall(r"\w+", text.lower())) - {
        "a", "an", "the", "of", "for", "on", "in", "to", "number", "and",
    }


def _column_matches(label, columns):
    """Best literal matches. Ties and synonyms are left to the LLM."""
    terms = _column_words(label)
    scores = {key: len(terms & _column_words(desc)) for key, desc in columns.items()}
    best = max(scores.values(), default=0)
    return [key for key, score in scores.items() if score and score == best]


def parse_columns(reply, columns, count):
    """Accept only a complete array of distinct, schema-checked column names."""
    if not isinstance(reply, str):
        return None
    fenced = _FENCE.fullmatch(reply)
    try:
        keys = json.loads(fenced[1] if fenced else reply)
    except ValueError:
        return None
    if not isinstance(keys, list) or len(keys) != count:
        return None
    for i, key in enumerate(keys):
        if not isinstance(key, str):
            return None
        if key not in columns:
            same = [c for c in columns if c.casefold() == key.casefold()]
            if len(same) != 1:
                return None
            keys[i] = same[0]
    return keys if len(set(keys)) == count else None


def column_messages(labels, columns):
    schema = "\n".join(f"{key}: {desc}" for key, desc in columns.items())
    return [
        {"role": "system", "content": (
            "Match each requested field to the exact case-sensitive column name in the schema. "
            "Return only a JSON array of column names in the requested order."
        )},
        {"role": "user", "content": (
            f"Schema (name: description)\n{schema}\n\n"
            f"Requested fields: {json.dumps(labels)}\n"
            f"Return exactly {len(labels)} column names."
        )},
    ]


# Basic aggregations, filters and joins

_AGG = {"average": "mean()", "mean": "mean()", "total": "sum()", "sum": "sum()",
        "median": "median()", "maximum": "max()", "minimum": "min()",
        "largest": "max()", "smallest": "min()"}
_COMPARISONS = {"at least": ">=", "at most": "<=", "strictly less than": "<",
                "strictly greater than": ">", "greater than": ">", "less than": "<"}
_GROUP = {"largest": "v.max()", "smallest": "v.min()",
          "difference between the largest and the smallest": "v.max() - v.min()"}
_NAME = r"[\w -]+?"
# One population, optionally related to a lookup table. Never swallow a
# second condition as part of the population name or unit.
_POPULATION = r"(?:all |the )?[\w-]+(?: (?:that )?belong to (?:a |an |the )?[\w-]+)?"


@dataclass
class TableRequest:
    fields: dict[str, str]
    columns: dict[str, tuple[str, str]]
    settings: dict
    lines: list[str]

    @property
    def labels(self):
        return list(self.fields.values())

    @property
    def schema(self):
        return {key: desc for key, (_, desc) in self.columns.items()}

    @property
    def messages(self):
        return column_messages(self.labels, self.schema)

    def program(self, reply):
        keys = parse_columns(reply, self.columns, len(self.fields))
        if keys is None:
            return None
        bindings = dict(zip(self.fields, keys))
        for role, name in bindings.items():
            label = self.fields[role].casefold()
            owner, desc = self.columns[name]
            # A normalized key is already used by the join. It can share
            # words with the attribute we need from the lookup table.
            join_key = self.settings[owner].get("join_key", {}).get("column")
            if name == join_key:
                return None
            local = {k: d for k, (f, d) in self.columns.items() if f == owner and k != join_key}
            exact = [k for k, (_, d) in self.columns.items() if d.casefold() == label]
            if len(exact) > 1:
                return None
            match = exact or _column_matches(label, local)
            if (match and name not in match) or IDENTIFIER.search(desc):
                return None
            if " per " in label and " per " not in desc.casefold():
                return None
        if len(self.settings) == 1:
            filename, = self.settings
            start = [f"df = tables[{filename!r}]"]
        else:
            # Put the dimension on the right, independent of input file order.
            lookup = self.columns[bindings["condition"]][0]
            primary, = self.settings.keys() - {lookup}
            if "measure" in bindings and self.columns[bindings["measure"]][0] != primary:
                return None
            left, right = (self.settings[f]["join_key"]["column"] for f in (primary, lookup))
            start = [
                f"df = tables[{primary!r}].merge(tables[{lookup!r}], left_on={left!r}, "
                f"right_on={right!r}, how='inner', validate='many_to_one')",
                f"if len(df) != len(tables[{primary!r}]): raise ValueError('Unmatched join keys')",
            ]
        # Only schema keys appear in the runner, quoted as literals. No model code.
        return "\n".join(start + [f"{k} = {v!r}" for k, v in bindings.items()] + self.lines)


def _condition(population, fields):
    if re.fullmatch(_POPULATION, population, re.I):
        return []
    numeric = re.fullmatch(
        rf"{_POPULATION} with (?:an? |the )?({_NAME})(?: of)? "
        rf"({'|'.join(_COMPARISONS)}) (-?\d+(?:\.\d+)?)(?: [a-z%²°/-]+){{0,3}}", population, re.I)
    category = re.fullmatch(rf"""{_POPULATION} whose ({_NAME}) is ['"]([^'"]+)['"]""", population, re.I)
    if numeric and not re.search(r"\b(?:and|or|except|before|after|in|from|during)\b", population, re.I):
        fields["condition"] = numeric[1]
        comparison = f"{_COMPARISONS[numeric[2].lower()]} {float(numeric[3])!r}"
    elif category:
        fields["condition"] = category[1]
        comparison = f"== {category[2]!r}"
    else:
        return None
    return [f"df = df[df[condition] {comparison}]"]


def _parse(question, context):
    """Recognize complete operations only. Unrecognized clauses defer to codegen."""
    fields = {}
    question = re.sub(r" \(in [^()]+\)$", "", question, flags=re.I)
    group = re.fullmatch(r"what is the (.+?) of these values", question, re.I)
    if group and group[1].lower() in _GROUP:
        by = re.search(rf"\bcompute the (\w+) ({_NAME}) for each (year of the )?({_NAME})\.", context, re.I)
        if not by or by[1].lower() not in {*_AGG, "number"}:
            return None
        group_key = "df[group].dt.year" if by[3] else "df[group]"
        if by[1].lower() == "number":
            if not re.fullmatch(r"of [\w-]+", by[2], re.I):
                return None
            reduce = ".size()"
        else:
            fields["measure"] = by[2]
            reduce = f"[measure].{_AGG[by[1].lower()]}"
        fields["group"] = by[4]
        where = re.findall(r"\bconsider only (.+?)\.(?: |$)", context, re.I)
        if len(where) > 1:
            return None
        lines = _condition(where[0], fields) if where else []
        if lines is None:
            return None
        return fields, lines + [
            f"v = df.groupby({group_key}){reduce}",
            f"RESULT = {_GROUP[group[1].lower()]}",
        ]

    if re.search(r"\b(?:for each|consider only|group by|per group)\b", context, re.I):
        return None
    missing = re.fullmatch(rf"for how many [\w-]+ is the ({_NAME}) missing(?: or not recorded)?", question, re.I)
    recorded = re.fullmatch(rf"how many [\w-]+ have an? recorded ({_NAME})", question, re.I)
    if missing or recorded:
        return {"measure": (missing or recorded)[1]}, [
            "RESULT = df[measure].isna().sum()" if missing else "RESULT = df[measure].count()"
        ]

    count = re.fullmatch(r"how many (.+)", question, re.I)
    ratio = re.fullmatch(r"what is its (\w+)(?: value)? over (.+)", question, re.I)
    aggregate = re.fullmatch(
        r"what is the (\w+) ([\w -]+?) (?:over|of) ((?:(?:all|the) )?[\w-]+(?: (?:with|whose|that) .+)?)",
        question, re.I)
    if count:
        lines = _condition(count[1], fields)
        if not lines:
            return None
        return fields, lines + ["RESULT = len(df)"]
    if ratio and ratio[1].lower() in _AGG:
        division = re.search(rf"\((?:the )?({_NAME}) divided by (?:the )?({_NAME})\)", context, re.I)
        if not division:
            return None
        fields.update(measure=division[1], denominator=division[2])
        expression = "(df[measure] / df[denominator])"
    elif aggregate and aggregate[1].lower() in _AGG:
        fields["measure"] = aggregate[2]
        expression = "df[measure]"
    else:
        return None
    lines = _condition(ratio[2] if ratio else aggregate[3], fields)
    if lines is None:
        return None
    method = _AGG[(ratio or aggregate)[1].lower()]
    return fields, lines + [f"RESULT = {expression}.{method}"]


def _simple_table_request(objective, file_paths, csv_settings):
    dictionary = next((Path(p) for p in file_paths if Path(p).name == "data_dictionary.csv"), None)
    if not dictionary:
        return None
    data = {n: v for n, v in csv_settings.items() if n != dictionary.name}
    if len(data) != 1 and (len(data) != 2 or not all("join_key" in v for v in data.values())):
        return None
    text = " ".join(objective.split())
    questions = re.findall(r"(?:^|(?<=\. ))((?:what is|(?:for )?how many) [^?]+)\?", text, re.I)
    if len(questions) != 1:
        return None
    context = text.replace(questions[0] + "?", "")
    modifiers = re.sub(r"\b(?:consider only|difference between)\b", "", text, flags=re.I)
    if re.search(r"\b(?:except|exclud\w+|restrict\w*|only|filter\w*|weighted|among|where|before|after|"
                 r"between|during|since|ignore rows|omit)\b", modifiers, re.I):
        return None
    parsed = _parse(questions[0], context)
    if not parsed:
        return None
    fields, lines = parsed
    if len(data) == 2 and ("condition" not in fields or "belong to" not in questions[0].lower()):
        return None
    if any(re.search(r"\b(?:by|of the|and|or|before|after|with|whose)\b", v, re.I)
           for v in fields.values()):
        return None
    columns = {}
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=csv_settings[dictionary.name]["sep"]):
            filename, key = row["file"], row["column"]
            if filename in data and key in data[filename]["na_values"]:
                if key in columns:
                    return None
                columns[key] = (filename, row["description"])
    if len(columns) != sum(len(s["na_values"]) for s in data.values()):
        return None
    decimals = re.search(r"\b(\d+) decimals?\b", text, re.I)
    if decimals:
        lines.append(f"RESULT = round(float(RESULT), {int(decimals[1])})")
    return TableRequest(fields, columns, data, lines)


# Table conditions, including date and category comparisons

_NUMBER = {
    "at least": ">=", "at most": "<=", "greater than": ">", "more than": ">",
    "less than": "<", "below": "<", "above": ">", "equal to": "==",
}
_DATE_COMPARISONS = {"before": "<", "after": ">", "on or before": "<=", "on or after": ">=", "on": "=="}
_SUBJECT = r"(?:(?:the |all )?[\w-]+ (?:that )?)?"
_POSSESSION = _SUBJECT + r"(?:with|have|has|whose) (?:an? |the )?"
_UNIT = r"(?: ?(?:(?:square|cubic|thousand|million) )?[a-z%²³€°£$/-]+(?: per [a-z²³]+)?)?"


@dataclass(frozen=True)
class Predicate:
    label: str
    keys: frozenset[str]
    comparison: str
    value: str | float | int
    accessor: str = ""

    def valid(self, key: str) -> bool:
        return key in self.keys

    def expression(self, role: str) -> str:
        if not role.isidentifier():
            raise ValueError("Invalid column role")
        return f"(df[{role}]{self.accessor} {self.comparison} {self.value!r})"


def coded_value(text: str, descriptions: dict[str, str]) -> tuple[str, str] | None:
    """Match a complete value name and optional field suffix against codebooks."""
    text = re.sub(r"^the ", "", text.strip().casefold())
    found = []
    for key, desc in descriptions.items():
        book = re.fullmatch(r"(.+?),? coded \(([^()]+)\)", desc.strip(), re.I)
        if not book:
            continue
        for item in book[2].split(","):
            code, _, name = item.strip().partition(" ")
            name = name.strip().casefold()
            if not name or not code:
                continue
            suffix = text[len(name) + 1:]
            if text == name or (text.startswith(name + " ") and
                                re.search(rf"\b{re.escape(suffix)}\b", book[1], re.I)):
                found.append((key, code))
    return found[0] if len(found) == 1 else None


def _date(text, descriptions, date_formats):
    match = re.fullmatch(
        r"([\w -]+?) "
        r"(on or before|on or after|before|after|on|in|during) ([\w, -]+)", text, re.I)
    if not match:
        return None
    label, op, when = match.groups()
    label = re.sub("^" + _SUBJECT + r"(?:with|have|has|were|was) (?:an? |the )?", "", label, flags=re.I)
    if re.search(r"\b(?:and|or|with|whose|before|after|in|since|from)\b", label, re.I):
        return None
    dates = {k: v for k, v in descriptions.items() if k in date_formats}
    # "date" alone cannot establish that an installation date is a delivery date.
    # Require evidence for the event even when only one date column exists.
    terms = _column_words(re.sub(r"\bborn\b", "birth", label, flags=re.I)) - {"date", "year", "day"}
    choices = _column_matches(" ".join(terms), dates) if terms else list(dates)
    if len(choices) != 1:
        return None
    key, = choices
    if op.lower() in ("in", "during"):
        if re.fullmatch(r"\d{4}", when):
            return Predicate(dates[key], frozenset({key}), "==", int(when), ".dt.year")
        try:
            value = datetime.strptime(when, "%B %Y").strftime("%Y-%m")
        except ValueError:
            return None
        return Predicate(dates[key], frozenset({key}), "==", value, ".dt.strftime('%Y-%m')")
    for fmt in ("%B %d, %Y", "%d %B %Y", "%Y-%m-%d"):
        try:
            day = datetime.strptime(when, fmt).date().isoformat()
        except ValueError:
            continue
        return Predicate(dates[key], frozenset({key}), _DATE_COMPARISONS[op.lower()], day, ".dt.normalize()")
    return None


def parse_condition(text: str, descriptions: dict[str, str], date_formats: dict[str, str]) -> Predicate | None:
    """Recognize a single date, codebook, named category or numeric restriction."""
    text = " ".join(text.split())
    if re.search(r"\b(?:not|except|without|excluding|never|unless)\b", text, re.I):
        return None
    date = _date(text, descriptions, date_formats)
    if date:
        return date
    coded = re.fullmatch(_SUBJECT + r"(?:of|belong to|belongs to) (?:the )?([\w -]+)", text, re.I)
    if coded and (value := coded_value(coded[1], descriptions)):
        key, code = value
        return Predicate(descriptions[key].split(",")[0], frozenset({key}), "==", code)

    if re.search(r"\b(?:and|or|before|after|between|during|where|since|from|on)\b", text, re.I):
        return None
    numeric = re.fullmatch(
        _POSSESSION + rf"([\w -]+?)(?: of| is)? (?:strictly )?({'|'.join(_NUMBER)}) "
        r"(-?\d+(?:\.\d+)?)" + _UNIT, text, re.I)
    category = re.fullmatch(_POSSESSION + r"""([\w -]+?) (?:is|of) ['"]([^'"]+)['"]""", text, re.I)
    field = re.fullmatch(
        _SUBJECT + r"""(?:have|has|with) ['"]([^'"]+)['"] in (?:the )?([\w -]+?) (?:field|column)""",
        text, re.I)
    if numeric and math.isfinite(float(numeric[3])):
        label, comparison, value = numeric[1], _NUMBER[numeric[2].lower()], float(numeric[3])
    elif category or field:
        label, value = category.groups() if category else (field[2], field[1])
        comparison = "=="
    else:
        return None
    if not _column_words(label) or re.search(r"\b(?:with|whose|have|has|in|above|below)\b", label, re.I):
        return None
    columns = {k: v for k, v in descriptions.items() if k not in date_formats and not IDENTIFIER.search(v)}
    keys = _column_matches(label, columns) or list(columns)
    return Predicate(label, frozenset(keys), comparison, value) if keys else None


def parse_filter(question: str, descriptions: dict[str, str], date_formats: dict[str, str]):
    """Compile conditional proportions over complete cases, or a matching row count."""
    question = question.strip().removesuffix("?")
    count = re.fullmatch(r"how many (.+?)(?: are there)?", question, re.I)
    if count:
        event = parse_condition(count[1], descriptions, date_formats)
        if event:
            return {"event": event.label}, [f"RESULT = {event.expression('event')}.sum()"], {"event": event}
        return None
    ratio = re.fullmatch(
        r"among (.+), what (percentage|fraction|proportion)(?: \(between 0 and 1\))? (.+)",
        question, re.I)
    if not ratio:
        return None
    population = parse_condition(ratio[1], descriptions, date_formats)
    event = parse_condition(ratio[3], descriptions, date_formats)
    if not population or not event:
        return None
    scale = 100 if ratio[2].lower() == "percentage" else 1
    lines = [
        "df = df.dropna(subset=[population, event])",
        f"df = df[{population.expression('population')}]",
        "if df.empty: raise ValueError('Undefined conditional proportion')",
        f"RESULT = {event.expression('event')}.mean() * {scale}",
    ]
    return ({"population": population.label, "event": event.label}, lines,
            {"population": population, "event": event})


# Statistics, derived values and grouped summaries

@dataclass
class CheckedRequest(TableRequest):
    allowed: dict[str, set[str]]

    def program(self, reply):
        keys = parse_columns(reply, self.columns, len(self.fields))
        if keys is None:
            return None
        for role, key in zip(self.fields, keys):
            if role in self.allowed and key not in self.allowed[role]:
                return None
        return super().program(reply)


def _statistic(text):
    """Return a pandas reducer and its input label. Ambiguous variance conventions abstain."""
    percentile = re.fullmatch(
        r"(\d+(?:\.\d+)?)(?:st|nd|rd|th) percentile of (?:the )?([\w -]+)"
        r"(?: \(linear interpolation[^()]*\))?", text, re.I)
    if percentile and 0 <= float(percentile[1]) <= 100 and not re.search(
        r"\b(?:or|nearest|higher|lower|midpoint)\b", text, re.I
    ):
        return f"quantile({float(percentile[1])/100!r}, interpolation='linear')", percentile[2]
    spread = re.fullmatch(
        r"(?:(sample|population) )?(standard deviation|variance) of (?:the )?([\w -]+?)"
        r"(?: \((sample|population)\b[^()]*\))?", text, re.I)
    if spread and (spread[1] or spread[4]):
        if spread[1] and spread[4] and spread[1].lower() != spread[4].lower():
            return None
        method = "var" if spread[2].lower() == "variance" else "std"
        ddof = int((spread[1] or spread[4]).lower() == "sample")
        divisor = re.search(r"\bdivid(?:ing|ed) by (.+?)\)", text, re.I)
        if divisor:
            explicit = re.sub(r"\s+", "", divisor[1]).replace("−", "-").lower()
            if explicit != ("n-1" if ddof else "n"):
                return None
        return f"{method}(ddof={ddof})", spread[3]
    word, _, label = text.partition(" ")
    if word.lower() in _AGG and re.fullmatch(r"[\w -]+", label):
        return _AGG[word.lower()], label
    return None


def _derived(context, descriptions, units, dates):
    """Identify operands in a stated formula, or a denominator with an explicit unit."""
    formula = re.search(
        r"\((?:the )?([\w -]+?) (divided by|multiplied by|times|plus|minus) (?:the )?([\w -]+)\)",
        context, re.I)
    if formula:
        op = {"divided by": "/", "multiplied by": "*", "times": "*", "plus": "+", "minus": "-"}
        return {"measure": formula[1], "operand": formula[3]}, op[formula[2].lower()], {}
    # Only use a per-unit denominator when one column is expressed in that unit.
    rate = re.search(r"\bconsider (?:the )?([\w -]+?) per ([\w -]+?)\.", context, re.I)
    if rate:
        unit = rate[2].lower().split(" of ")[0].removesuffix("s")
        candidates = [k for k, u in units.items() if u.lower().removesuffix("s") == unit]
        if len(candidates) == 1:
            key, = candidates
            return {"measure": rate[1], "operand": descriptions[key]}, "/", {"operand": {key}}
    interval = re.search(
        r"\b(?:number of days|days elapsed) (?:between|from) (?:the )?([\w -]+?) (?:and|to) "
        r"(?:the )?([\w -]+?)(?:\.|\))", context, re.I)
    if interval and len(dates) >= 2:
        return ({"measure": interval[2], "operand": interval[1]}, "days",
                {"measure": set(dates), "operand": set(dates)})
    return None


def _where(population, fields, allowed, descriptions, dates):
    if re.fullmatch(r"(?:(?:the|all) )?[\w-]+", population, re.I):
        return []
    pred = parse_condition(population, descriptions, dates)
    if pred is None:
        return None
    fields["condition"] = pred.label
    allowed["condition"] = {k for k in descriptions if pred.valid(k)}
    return [f"df = df[{pred.expression('condition')}]"]


def _aggregate(question, context, descriptions, dates, units):
    if re.search(r"\b(?:for each|consider only|per group|rank the)\b", context, re.I):
        return None
    # Keep phrases such as 'number of items' together and never swallow a
    # condition like 'of the north site' into a measure label.
    parts = re.fullmatch(r"what is (?:the|its) (.+?) over ((?:all|the) .+)", question, re.I)
    if not parts:
        parts = re.fullmatch(r"what is (?:the|its) (.+?) of ((?:all|the) .+)", question, re.I)
    if not parts:
        return None
    spec, population = parts.groups()
    if question.lower().startswith("what is its "):
        method = _AGG.get(spec.lower().removesuffix(" value"))
        derived = _derived(context, descriptions, units, dates)
        if not method or not derived:
            return None
        fields, op, allowed = derived
        if op == "days":
            expr = "(df[measure] - df[operand]).dt.days"
        elif op == "/":
            expr = "(df[measure] / df[operand].replace(0, float('nan')))"
        elif op == "-" and dates:
            expr = "(df[measure] - df[operand])"
            if re.search(r"\b(?:in days|number of days|days elapsed)\b", context, re.I):
                allowed = {"measure": set(dates), "operand": set(dates)}
                expr += ".dt.days"
        else:
            expr = f"(df[measure] {op} df[operand])"
    else:
        stat = _statistic(spec)
        if not stat:
            return None
        method, label = stat
        fields, allowed = {"measure": label}, {}
        expr = "df[measure]"
    lines = _where(population, fields, allowed, descriptions, dates)
    if lines is None:
        return None
    return fields, lines + [f"RESULT = {expr}.{method}"], allowed


def _group(question, context, descriptions, dates, joined):
    fields, allowed = {}, {}
    rank = re.fullmatch(r"what is the rank of (?:the )?(.+)", question, re.I)
    if rank and not joined:
        order = re.search(
            r"\brank the ([\w -]+?) values by the (.+?), from (highest|lowest) \(rank 1\) to "
            r"(lowest|highest)\.", context, re.I)
        if not order or order[3].lower() == order[4].lower():
            return None
        stat = _statistic(order[2])
        group_label = order[1]
        target = coded_value(rank[1], descriptions)
        if not target:
            return None
        key, value = target
        allowed["group"] = {key}
        ascending = order[3].lower() == "lowest"
        if re.search(r"\b(?:tie|ties|tied|dense|tie-break)\b", context, re.I):
            return None
        result = f"v.rank(method='min', ascending={ascending}).loc[{value!r}]"
        group_key = "df[group]"
    else:
        outer = re.fullmatch(r"what is the (.+?)(?: of these values| value)", question, re.I)
        if not outer or outer[1].lower() not in _GROUP:
            return None
        result = _GROUP[outer[1].lower()]
        if joined:
            by = re.search(r"\bgroup the [\w-]+ by the ([\w -]+?) of their [\w -]+? "
                           r"and compute the ([\w -]+?) per group\.", context, re.I)
            if not by or "consider only" in context.lower():
                return None
            stat, group_label = _statistic(by[2]), by[1]
            # TableRequest treats 'condition' as the lookup column for a checked join.
            group_key = "df[condition]"
        else:
            by = re.search(r"\bcompute the (.+?) for each (year of the )?([\w -]+?)\.", context, re.I)
            if not by:
                return None
            stat, group_label = _statistic(by[1]), by[3]
            if re.fullmatch(r"number of [\w-]+", by[1], re.I):
                stat = ("size()", None)
            group_key = "df[group].dt.year" if by[2] else "df[group]"
            if by[2]:
                allowed["group"] = set(dates)
    if not stat:
        return None
    method, measure = stat
    if measure:
        fields["measure"] = measure
    fields["condition" if joined else "group"] = group_label
    clauses = re.findall(r"\bconsider only (.+?)\.(?: |$)", context, re.I)
    if len(clauses) != len(re.findall(r"\bconsider only\b", context, re.I)) or len(clauses) > 1:
        return None
    lines = _where(clauses[0], fields, allowed, descriptions, dates) if clauses else []
    if lines is None:
        return None
    series = "[measure]" if measure else ""
    lines += [f"v = df.groupby({group_key}){series}.{method}", f"RESULT = {result}"]
    return fields, lines, allowed


def make_table_request(objective, file_paths, csv_settings):
    text = " ".join(objective.split())
    if re.search(r"\b(?:except|exclud\w+|weighted|restrict\w*|omit|ignore rows|filter\w*)\b", text, re.I):
        return None
    if re.search(r"\bonly\b", re.sub("consider only ", "", text, flags=re.I), re.I):
        return None
    if re.search(r"(?:^|[.!?] )(?:keep|retain|select|use|discard|remove|include)\b"
                 r"(?! one copy)[^.!?]*\b(?:where|with|whose|in|from|before|after|that)\b", text, re.I):
        return None
    if not re.search(r"\b(?:divided by|multiplied by|minus|plus|times)\b", text, re.I):
        basic = _simple_table_request(objective, file_paths, csv_settings)
        if basic:
            return basic
    dictionary = next((Path(p) for p in file_paths if Path(p).name == "data_dictionary.csv"), None)
    if not dictionary:
        return None
    data = {n: s for n, s in csv_settings.items() if n != dictionary.name}
    joined = len(data) == 2 and all("join_key" in s for s in data.values())
    if len(data) != 1 and not joined:
        return None
    questions = re.findall(r"(?:^|(?<=\. ))((?:among |what is |how many )[^?]+)\?", text, re.I)
    if len(questions) != 1:
        return None
    context = text.replace(questions[0] + "?", "")
    question = re.sub(r" \(in [^()]+\)$", "", questions[0], flags=re.I)
    if questions[0].lower().endswith("(in days)"):
        context += " in days"
    columns, units = {}, {}
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=csv_settings[dictionary.name]["sep"]):
            filename, key = row["file"], row["column"]
            if filename in data and key in data[filename]["na_values"]:
                if key in columns or not row["description"]:
                    return None
                columns[key] = (filename, row["description"])
                units[key] = row.get("unit") or ""
    if len(columns) != sum(len(s["na_values"]) for s in data.values()):
        return None
    descriptions = {k: d for k, (_, d) in columns.items()}
    dates = {k: fmt for s in data.values() for k, fmt in s.get("date_formats", {}).items()}
    parsed = _group(question, context, descriptions, dates, joined)
    if not joined and not parsed and "consider only" not in context.lower():
        pred = parse_filter(question, descriptions, dates)
        if pred:
            fields, lines, guards = pred
            parsed = fields, lines, {role: {k for k in descriptions if guard.valid(k)}
                                     for role, guard in guards.items()}
        else:
            parsed = _aggregate(question, context, descriptions, dates, units)
    if not parsed:
        return None
    fields, lines, allowed = parsed
    if not all(allowed.values()) or any(re.search(r"\b(?:and|or|whose|with|where)\b", label, re.I)
                                        for label in fields.values()):
        return None
    decimals = re.search(r"\b(\d+) decimals?\b", text, re.I)
    if decimals:
        lines.append(f"RESULT = round(float(RESULT), {int(decimals[1])})")
    return CheckedRequest(fields, columns, data, lines, allowed)


# Regression with checked predictors and training filters

@dataclass
class FitRequest:
    labels: list[str]
    schema: dict[str, str]
    lines: list[str]

    @property
    def messages(self):
        return column_messages(self.labels, self.schema)

    def program(self, reply: str) -> str | None:
        """Only interpolate validated identifiers as Python string literals."""
        features = parse_columns(reply, self.schema, len(self.labels))
        if features is None:
            return None
        for label, key in zip(self.labels, features):
            matches = _column_matches(label, self.schema)
            if matches and key not in matches:
                return None
        return "\n".join([f"features = {features!r}", *self.lines])


def _filter(frame, clause, columns):
    """Recognize an entire condition or abstain, never silently drop one."""
    if not clause:
        return []
    year = re.fullmatch(r"with (?:an? )?([\w ]*\byear\b[\w ]*) of (\d{4}) or (earlier|later)", clause, re.I)
    category = re.fullmatch(r"""(?:whose|where) ([\w ]+) is ['"]([^'"]+)['"]""", clause, re.I)
    if year:
        matches = _column_matches(year[1], {k: v for k, v in columns.items() if "year" in _column_words(v)})
        op = "<=" if year[3].lower() == "earlier" else ">="
        value = int(year[2])
    elif category:
        matches = _column_matches(category[1], columns)
        op, value = "==", category[2]
    else:
        return None
    if len(matches) != 1:
        return None
    return [f"{frame} = {frame}[{frame}[{matches[0]!r}] {op} {value!r}]"]


def _answer(question, labels, columns, logistic):
    """Return fixed operations for supported statistics and test predictions."""
    coef = re.fullmatch(r"what is the coefficient of (.+?)(?: \(.*\))?", question, re.I)
    if coef:
        indices = [i for i, label in enumerate(labels) if _column_words(label) == _column_words(coef[1])]
        if len(indices) == 1:
            return [f"RESULT = model.coef_.ravel()[{indices[0]}]"]
        return None
    if re.fullmatch(r"what is the intercept(?: of the (?:fitted )?model)?", question, re.I):
        return ["RESULT = model.intercept_[0]" if logistic else "RESULT = model.intercept_"]
    score = r"what is the (?:R²|R\^?2) (?:of the fit )?on the training (?:rows|data)(?: it used)?"
    if not logistic and re.fullmatch(score, question, re.I):
        return ["RESULT = model.score(train[features], y)"]

    if logistic and "probability" not in question.lower():
        return None
    lines = ["test = tables['test.csv']"]
    single = re.fullmatch(
        r"what is the predicted .+? for [\w ]+ (\d+) (?:of|in|from) test\.csv", question, re.I)
    mean = re.fullmatch(
        r"what is the (?:mean|average) predicted .+? (?:over|for) .*?test\.csv(.*)", question, re.I)
    count = re.fullmatch(
        r"how many [\w ]+ test\.csv(.*?) have a predicted probability .*? at least (\d+(?:\.\d+)?)",
        question, re.I)
    if single:
        ids = [k for k, desc in columns.items() if IDENTIFIER.search(desc)]
        if len(ids) != 1:
            return None
        lines += [f"test = test[test[{ids[0]!r}] == {int(single[1])}]",
                  "if len(test) != 1: raise ValueError('Ambiguous test row')"]
        expression = "prediction[0]"
    elif mean or (logistic and count and 0 <= float(count[2]) <= 1):
        conditions = _filter("test", (mean or count)[1].strip(), columns)
        if conditions is None:
            return None
        lines.extend(conditions)
        expression = "prediction.mean()" if mean else f"(prediction >= {float(count[2])!r}).sum()"
    else:
        return None
    prediction = ("model.predict_proba(test[features])[:, 1]" if logistic
                  else "model.predict(test[features])")
    return [*lines, f"prediction = {prediction}", f"RESULT = {expression}"]


def make_fit_request(objective: str, file_paths: list[str], csv_settings: dict) -> FitRequest | None:
    """Require a single train-only target and ordinary regression with intercept."""
    paths = {Path(p).name: Path(p) for p in file_paths}
    if not {"train.csv", "test.csv", "data_dictionary.csv"} <= paths.keys() & csv_settings.keys():
        return None
    text = " ".join(objective.split())
    fit = re.search(
        r"\bfit (?:an? )?(?:(?:ordinary )?least[- ]squares |OLS )?"
        r"(linear|logistic) regression ([^.;?]+?) on ([^.;?]+?),? using [\w ]*train\.csv([^.;?]*)",
        text, re.I,
    )
    questions = re.findall(r"\b((?:what is|how many) [^?]+)\?", text, re.I)
    if not fit or len(questions) != 1:
        return None
    logistic = fit[1].lower() == "logistic"
    options = r"without regulari[zs]ation,? " if logistic else ""
    outcome = re.fullmatch(options + r"with an intercept,? of (.+)", fit[2], re.I)
    action = r"(?:use|include|consider|train|keep|retain|fit)"
    if not outcome or re.search(
        rf"\b(?:only {action}|{action} only|restrict\w*|except|exclud\w+|filter\w*|discard|omit)\b",
        text, re.I,
    ):
        return None
    labels = re.split(r",\s*(?:and )?| and ", re.sub(r"^the ", "", fit[3], flags=re.I), flags=re.I)
    train = csv_settings["train.csv"]["na_values"].keys()
    test = csv_settings["test.csv"]["na_values"].keys()
    if len(train - test) != 1:
        return None
    target, = train - test
    with paths["data_dictionary.csv"].open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, delimiter=csv_settings["data_dictionary.csv"]["sep"])
        schema = {r.get("column"): r.get("description") for r in rows
                  if r.get("file") == "train.csv" and r.get("column") in train}
    if not train <= schema.keys() or not all(schema.values()):
        return None
    columns = {key: schema[key] for key in train if key in test}
    # A missing test column alone is insufficient if the objective names a shared field.
    requested = _column_words(outcome[1].split("(")[0])
    if requested and any(requested == _column_words(desc) for desc in columns.values()):
        return None
    forbidden = re.findall(r"""do not use the column described as ['"]([^'"]+)['"]""", text, re.I)
    if re.search(r"\bdo not use\b", text, re.I) and not forbidden:
        return None
    for desc in forbidden:
        matches = [k for k, v in columns.items() if v.lower() == desc.lower()]
        if len(matches) != 1:
            return None
        del columns[matches[0]]
    conditions = _filter("train", fit[4].strip(), columns)
    answer = _answer(questions[0], labels, columns, logistic)
    if conditions is None or answer is None:
        return None
    lines = [
        "from sklearn.linear_model import LinearRegression, LogisticRegression",
        f"train = tables['train.csv'].dropna(subset=features + [{target!r}])",
        *conditions,
        f"y = train[{target!r}]",
    ]
    if logistic:
        mapping = re.findall(r"\b([A-Za-z]+)\s*=\s*([01])\b", fit[2])
        if mapping and len(mapping) == 2 and {n for _, n in mapping} == {"0", "1"}:
            encoding = {k: int(v) for k, v in mapping}
            lines.append(f"y = y.map({encoding!r})")
        elif not re.search(r"\(1\) versus [^()]+ \(0\)", fit[2], re.I):
            return None
        lines += [
            "if set(y) != {0, 1}: raise ValueError('Unexpected class labels')",
            "model = LogisticRegression(penalty=None, max_iter=1500, tol=1e-9)",
        ]
    else:
        lines.append("model = LinearRegression()")
    lines.extend(["model.fit(train[features], y)", *answer])
    decimals = re.search(r"\b(\d+) decimals?\b", text, re.I)
    if decimals:
        lines.append(f"RESULT = round(float(RESULT), {int(decimals[1])})")
    candidates = {key: desc for key, desc in columns.items() if not IDENTIFIER.search(desc)}
    return FitRequest(labels, candidates, lines) if len(candidates) >= len(labels) else None


# Shorter fallback prompt for tables with a known layout

def ready_frame(question, files, settings):
    """Expose the actual physical keys and prepared dates. Refuse uncertain joins."""
    dictionary = next((Path(p) for p in files if Path(p).name == "data_dictionary.csv"), None)
    if not dictionary:
        return None
    data = {n: v for n, v in settings.items() if n != dictionary.name}
    lines = ["import pandas as pd", "import numpy as np"]
    if len(data) == 1:
        name, = data
        lines.append(f"df = tables[{name!r}]")
    elif len(data) == 2 and all("join_key" in v for v in data.values()):
        left, right = data
        if data[left]["na_values"].keys() & data[right]["na_values"].keys():
            return None
        a, b = [v["join_key"]["column"] for v in data.values()]
        lines.append(f"df = tables[{left!r}].merge(tables[{right!r}], left_on={a!r}, right_on={b!r})")
    else:
        return None
    schema = []
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=settings[dictionary.name]["sep"]):
            name, key = row["file"], row["column"]
            if name in data and key in data[name]["na_values"]:
                is_date = key in data[name].get("date_formats", {})
                unit = row.get("unit")
                note = " [datetime, use .dt]" if is_date else f" [{unit}]" if unit else ""
                schema.append(f"df[{key!r}] = {row['description']}{note}")
    if not schema:
        return None
    # Strip standalone file-format statements handled by the shared loader.
    skip = re.compile(
        r"(?:missing values are (?:written|left empty)|dates (?:in |are )|"
        r"[^.]+\.csv uses |in [^.]+\.csv, columns are separated |"
        r"some [\w -]+ appear twice in |[^.]+\.csv contains duplicated? rows|"
        r"the [\w -]+ values carry their unit|you are given .+with a data dictionary\.|"
        r"[^.]+\.csv lists .+data_dictionary\.csv describes its columns\.|"
        r"the attached files describe [^.]+\.$)", re.I)
    parts = re.split(r"(?<=[.!?])\s+", question)
    query = " ".join(s for s in parts if "?" in s or not skip.match(s))
    prompt = [
        {"role": "system", "content": (
            "Write concise pandas code for the question. Return only executable Python. "
            "The complete cleaned data is already in df. pandas as pd and numpy as np are ready. "
            "Use the given column names exactly. Never load a file, redefine df with sample data, "
            "or invent columns. Missing values are NaN, numbers have units stripped, percentages "
            "are in points. Drop missing values only from columns needed for the computation. "
            "Apply the row filters before computing statistics. End with RESULT = one numeric scalar."
        )},
        {"role": "user", "content": (
            "Columns of df" + (" (already joined)" if len(data) == 2 else "") + "\n"
            + "\n".join(schema) + "\n\nQuestion\n" + query + "\n\nUse at most 8 lines. Code only."
        )},
    ]
    return prompt, "\n".join(lines) + "\n"


# Routing and agent entry point (agent.py)

def _route_task(objective: str, file_paths: list[str]) -> str:
    """Choose the solver route for one task.

    The routing rules are deliberately simple:

    1. A task without files is a calculation task.
    2. A task with files that mentions fitting or regression is a fit task.
    3. Every other task with files is a table task.

    The function returns ``"calc"``, ``"fit"``, or ``"table"``.
    """
    if not file_paths:
        return "calc"

    objective_lower = objective.lower()
    fit_terms = ("fit ", "regression")

    if any(term in objective_lower for term in fit_terms):
        return "fit"

    return "table"


def _execute_answer(
    reply: str, file_paths: list[str], clock: Clock, csv_settings: dict | None = None
) -> float:
    """Execute and validate a reply within the time left for this batch."""
    timeout_s = min(PROGRAM_TIMEOUT_S, clock.left())
    if timeout_s <= 0:
        raise TimeoutError("No time left to run the program")

    result = execute_program(reply, file_paths, timeout_s=timeout_s, csv_settings=csv_settings)
    return validate_result(result)


class Agent:
    """Coordinate model generation and the deterministic pipeline."""

    retry_limit = MAX_RETRIES_PER_BATCH

    def __init__(self, log_model_io: bool = False):
        self.log_model_io = log_model_io
        self.last_batch_log: list[dict] = []
        self.llm = load_llm(MODEL_ID)

    def solve(self, tasks: list[dict]) -> list[dict]:
        """Orchestrates all the pipeline to return one numeric answer per task in the original order."""
        clock = Clock(seconds=40.0, margin=SAFETY_MARGIN_S)
        self.last_batch_log = []
        if self.log_model_io:
            # Keep one log per input, including tasks answered without the model.
            self.last_batch_log = [{"id": t["id"], "messages": None, "reply": None} for t in tasks]

        # Build the dictionnary that will store future answer to the 8 tasks of this batch
        answers = [{"id": task["id"], "answer": 0.0} for task in tasks]
        # Build the list that will store the prompts of the 8 tasks of this batch
        conversations = []
        task_indices = []
        csv_settings_by_index = {}

        # Build the prompts and all the input data we will feed the LLM with
        for index, task in enumerate(tasks):
            if clock.left() <= EXECUTION_RESERVE_S:
                break

            try:
                objective = task["objective"]
                file_paths = task["files"]
                # Rules only handle recognised calculations without attached files.
                match = solve_rule(objective, file_paths)
                if match is not None:
                    answer, rule = match
                    answers[index]["answer"] = answer
                    if self.log_model_io:
                        self.last_batch_log[index].update(stage="rules", rule=rule, result=answer)
                    continue

                route = _route_task(objective, file_paths)
                # Only the card goes to the LLM. Keep the CSV settings for execution.
                data_card = None
                if file_paths:
                    data_card, csv_settings_by_index[index] = build_data_card(objective, file_paths)
                # Build the prompt associated with this question (deterministic)
                conversation = build_prompt(objective, route, data_card)
            except Exception:
                continue

            conversations.append(conversation)
            task_indices.append(index)
            if self.log_model_io:
                self.last_batch_log[index]["messages"] = conversation

        # Reserve these seconds for running and validating the programs after generation.
        generation_time = clock.left() - EXECUTION_RESERVE_S
        if not conversations or generation_time <= 0:
            return answers

        # CSV planning and fallback generation share the original execution deadline.
        try:
            if csv_settings_by_index and generation_time >= 3:
                replies = self._generate_with_csv(
                    tasks, task_indices, conversations, csv_settings_by_index, clock
                )
            else:
                replies = self.generate_programs(conversations, max_time=generation_time)
        except Exception:
            return answers

        if self.log_model_io:
            for index, reply in zip(task_indices, replies):
                self.last_batch_log[index]["reply"] = reply

        if clock.left() <= 0:
            return answers

        def run_programs(indices, programs, *, retry=False):
            """Use the same executor, CSV settings and clock for both attempts."""
            errors = {}
            pending = {}
            for index, reply in zip(indices, programs):
                if reply.strip():
                    future = workers.submit(
                        _execute_answer, reply, tasks[index]["files"], clock, csv_settings_by_index.get(index)
                    )
                    pending[future] = index

            # Wait for the jobs within the time left in this solve() call.
            finished, _ = wait(pending, timeout=max(0.0, clock.left()))
            for future in finished:
                index = pending[future]
                record = self.last_batch_log[index] if self.log_model_io else None
                try:
                    answer = future.result()
                except Exception as error:
                    errors[index] = f"{type(error).__name__}: {error}"
                    if record is not None:
                        record["retry_error" if retry else "error"] = errors[index]
                else:
                    answers[index]["answer"] = answer
                    if record is not None:
                        if retry:
                            record["initial_error"] = record.pop("error")
                        record["result"] = answer
            return errors

        workers = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        try:
            errors = run_programs(task_indices, replies)
            if not errors or not self.retry_limit or clock.left() < MIN_RETRY_BUDGET_S:
                return answers

            # Select by input order, independently of when the workers finished.
            failed = sorted(errors)[:self.retry_limit]
            retry_prompts = []
            try:
                for index, messages, reply in zip(task_indices, conversations, replies):
                    if index in failed:
                        route = _route_task(tasks[index]["objective"], tasks[index]["files"])
                        retry_prompts.append(build_retry_prompt(messages, _recover_code(reply), errors[index], route))

                corrections = self.llm.chat(
                    retry_prompts,
                    max_new_tokens=RETRY_TOKEN_LIMIT,
                    temperature=0.0,
                    batch_size=len(retry_prompts),
                    thinking=False,
                    max_time=clock.left() - RETRY_EXECUTION_RESERVE_S,
                )
            except Exception:
                return answers

            if self.log_model_io:
                for index, prompt, reply in zip(failed, retry_prompts, corrections):
                    self.last_batch_log[index].update(retry_messages=prompt, retry_reply=reply)
            if clock.left() > 0:
                run_programs(failed, corrections, retry=True)
        finally:
            workers.shutdown(wait=False, cancel_futures=True)

        return answers

    def _generate_with_csv(self, tasks, indices, conversations, settings, clock):
        """Share a short column-selection call and the original generation budget."""
        programs = {}
        requests = []
        table_indices = set()
        for index in indices:
            if index not in settings or clock.left() - EXECUTION_RESERVE_S < 3:
                continue
            task = tasks[index]
            text, files = task["objective"], task["files"]
            route = _route_task(text, files)
            if route == "table":
                table_indices.add(index)
            build = make_fit_request if route == "fit" else make_table_request
            try:
                request = build(text, files, settings[index])
                if request:
                    messages = request.messages
                    requests.append((index, route, request, messages))
                    if self.log_model_io:
                        self.last_batch_log[index]["plan_messages"] = messages
            except Exception as error:
                if self.log_model_io:
                    self.last_batch_log[index]["plan_error"] = str(error)

        remaining = clock.left() - EXECUTION_RESERVE_S
        if requests and remaining > 2:
            try:
                mappings = self.llm.chat(
                    [messages for _, _, _, messages in requests],
                    max_new_tokens=80, temperature=0.0, thinking=False,
                    batch_size=LLM_BATCH_SIZE, max_time=min(6.0, remaining / 3),
                )
            except Exception as error:
                mappings = []
                if self.log_model_io:
                    for index, _, _, _ in requests:
                        self.last_batch_log[index]["plan_error"] = str(error)

            for (index, route, request, _), reply in zip(requests, mappings or []):
                if self.log_model_io:
                    self.last_batch_log[index]["plan_reply"] = reply
                try:
                    code = request.program(reply)
                    if code:
                        programs[index] = code
                        if self.log_model_io:
                            self.last_batch_log[index]["plan"] = route
                except Exception as error:
                    if self.log_model_io:
                        self.last_batch_log[index]["plan_error"] = str(error)

        # Keep the original conversations for retries, even when using a shorter prompt.
        pending = []
        for index, messages in zip(indices, conversations):
            if index in programs:
                continue
            prefix = ""
            if index in table_indices and clock.left() - EXECUTION_RESERVE_S >= 3:
                task = tasks[index]
                try:
                    view = ready_frame(task["objective"], task["files"], settings[index])
                    if view:
                        messages, prefix = view
                        if self.log_model_io:
                            self.last_batch_log[index]["compact_messages"] = messages
                except (OSError, KeyError, ValueError, TypeError, csv.Error):
                    pass
            pending.append((index, messages, prefix))

        remaining = clock.left() - EXECUTION_RESERVE_S
        if pending and remaining > 0:
            try:
                replies = self.generate_programs([messages for _, messages, _ in pending], max_time=remaining)
            except Exception as error:
                # A failed fallback must leave completed programs intact.
                replies = []
                if self.log_model_io:
                    for index, _, _ in pending:
                        self.last_batch_log[index]["generation_error"] = str(error)
            for (index, _, prefix), reply in zip(pending, replies or []):
                if isinstance(reply, str) and reply.strip():
                    programs[index] = prefix + _recover_code(reply) if prefix else reply

        return [programs.get(index, "") for index in indices]

    def generate_programs(
        self,
        conversations: list[list[dict[str, str]]],
        max_time: float | None = None,
    ) -> list[str]:
        """Generate one Python reply per prepared conversation."""
        return self.llm.chat(
            conversations,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.0,
            batch_size=LLM_BATCH_SIZE,
            thinking=False,
            max_time=max_time,
        )
