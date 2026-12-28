"""ML Arena DS-Harness (challenge 194) — PyTorch runtime (torch).

Upload this file alone as agent.py. It includes the DS-Harness helpers and
loads Qwen2.5-Coder-1.5B-Instruct from the platform cache. The agent applies
calculation rules, prepares CSV tables and retries failed programs once.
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

_NUM = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:e[+-]?[0-9]+)?"
_LIST = rf"{_NUM}(?:\s*,\s+{_NUM})+(?:\s*,?\s+and\s+{_NUM})?"
_DATE = (
    r"(?:\d{4}-\d{2}-\d{2}|\d{1,2} [a-z]+ \d{4}|"
    r"[a-z]+ \d{1,2},? \d{4})"
)
_CURRENCY = r"(?:euros?|dollars?|pounds?|eur|usd|gbp)"
_PRECISION = re.compile(
    r"\s*(?:round (?:(?:your|the) answer )?to|"
    r"give (?:the answer )?rounded to|report (?:it|the answer) with)"
    r" (\d+) decimals?(?: places?)?\.?$"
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
    special = re.fullmatch(rf"the base[- ](\d+) logarithm of ({_NUM})", expression)
    if special:
        return math.log(float(special[2]), int(special[1]))
    special = re.fullmatch(rf"the (square|cube) root of ({_NUM})", expression)
    if special:
        value = float(special[2])
        return math.sqrt(value) if special[1] == "square" else math.cbrt(value)
    special = re.fullmatch(
        rf"({_NUM}) raised to the power ({_NUM})(?:\s*/\s*({_NUM}))?", expression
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
        and re.fullmatch(r"[0-9.e+\-*/×÷() ]+", expression)
    ):
        return calculator(expression)
    return None


def _statistics(text: str) -> float | None:
    question = re.split(r"(?<=[.!?])\s+", text)[-1]
    summary = re.fullmatch(
        r"(?:what is|compute|calculate|find) (?:(?:the|their) )?(.+?)"
        r"(?: \(divide by (?:n|n-1)\))?", question
    )
    measure = summary[1] if summary else None
    if measure in {"weighted mean", "weighted average", "weighted mean of the marks"}:
        pairs = re.findall(
            rf"({_NUM})\s+in [^,()]+\((?:coefficient|weight) ({_NUM})\)", text
        )
        if len(pairs) >= 2:
            values, weights = zip(*((float(x), float(w)) for x, w in pairs))
            return statistics.fmean(values, weights)

    lists = re.findall(_LIST, text)
    if len(lists) != 1:
        return None
    values = [float(value) for value in re.findall(_NUM, lists[0])]
    compare = re.search(
        rf"\b(greater than or equal to|less than or equal to|at least|at most|"
        rf"above|below|greater than|less than|equal to) ({_NUM})", question
    )
    if compare and re.search(r"\b(how many|count)\b", question):
        compare_func = {
            "greater than or equal to": operator.ge, "at least": operator.ge,
            "less than or equal to": operator.le, "at most": operator.le,
            "above": operator.gt, "greater than": operator.gt,
            "below": operator.lt, "less than": operator.lt, "equal to": operator.eq,
        }[compare[1]]
        return sum(compare_func(value, float(compare[2])) for value in values)
    for description, operation in (
        ("population standard deviation", statistics.pstdev),
        ("sample standard deviation", statistics.stdev),
        ("population variance", statistics.pvariance),
        ("sample variance", statistics.variance),
        ("geometric mean", statistics.geometric_mean),
        ("median", statistics.median),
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
    amounts = [float(value) for value in re.findall(rf"({_NUM}) {_CURRENCY}\b", text)]
    rate = re.search(rf"({_NUM})% (?:compound interest )?per year", text)
    if not amounts or not rate:
        return None
    factor = 1 + float(rate[1]) / 100
    years = re.search(r"\bafter (\d+) years?\b", text)
    if len(amounts) == 1 and years and 0 < factor:
        return amounts[0] * factor ** int(years[1])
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
            rf"({_NUM}) {_CURRENCY} (?:once|after) an? ({_NUM})% (increase|decrease)", text
        )
        if match:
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
    match = re.fullmatch(rf"(?:what is|compute|calculate) ({_NUM})% of ({_NUM})", text)
    if match:
        return float(match[1]) * float(match[2]) / 100
    return None


def _expected_value(text: str) -> float | None:
    if not re.search(r"\bexpected (?:gain|payout|value|return)\b", text):
        return None
    pairs = re.findall(rf"({_NUM}) {_CURRENCY} with probability ({_NUM})%", text)
    currency_amounts = re.findall(rf"{_NUM} {_CURRENCY}\b", text)
    if len(pairs) > 1 and len(pairs) == text.count("%") == len(currency_amounts):
        payouts, probabilities = zip(*((float(x), float(w)) for x, w in pairs))
        if all(0 <= p <= 100 for p in probabilities) and math.isclose(sum(probabilities), 100):
            return sum(x * p for x, p in zip(payouts, probabilities)) / 100
    return None


_RULES = (
    _arithmetic, _statistics, _dates, _integers, _growth, _percentages, _expected_value,
)


def solve_rule(objective: str, file_paths: list[str]) -> tuple[float, str] | None:
    """Return a recognized calculation and rule name, or abstain."""
    if file_paths or not objective or len(objective) > 2000:
        return None
    text = " ".join(objective.lower().replace("−", "-").split())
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

        # Generate programs for the remaining tasks in one batch.
        try:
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
