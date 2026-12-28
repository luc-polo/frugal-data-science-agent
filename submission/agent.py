"""ML Arena DS-Harness submission for the PyTorch runtime.

Bundled from the main agent at b5211b4 with the required DS-Harness helpers.
Upload this file as agent.py. The model is loaded from the platform cache.
"""

import ast
import csv
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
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


# CSV helpers supplied to generated programs (agent_core/csv_helpers.py)

def build_csv_helpers(csv_settings: dict) -> str:
    """Include this task's CSV settings in the runner's source code."""
    return f"_CSV_SETTINGS = {csv_settings!r}\n{_HELPERS}"


# The runner starts a fresh Python process, so it needs the source of both functions.
_HELPERS = r"""
def read_table(name, **options):
    import pandas as pd

    defaults = dict(encoding="utf-8-sig", **_CSV_SETTINGS[name])
    defaults.update(options)
    return pd.read_csv(name, **defaults)


def num(values, decimal=None, missing=None, thousands=None):
    import pandas as pd

    if pd.api.types.is_numeric_dtype(values):
        result = pd.to_numeric(values, errors="coerce")
    else:
        text = (
            values.astype("string")
            .str.strip()
            .str.replace("−", "-", regex=False)
            .str.replace(r"(?<=\d)[ \u00a0\u202f]+(?=\d)", "", regex=True)
            .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
            .str.replace(r"^([+-]?)\s*[$€£¥]\s*", r"\1", regex=True)
        )
        numbers = text.str.extract(
            r"^([+-]?(?:\d[\d.,]*|[.,]\d+)(?:[eE][+-]?\d+)?)"
            r"\s*(?:[%$€£¥]|[A-Za-zµμ°][A-Za-z\d%€£µμ°/^.\-²³ ]*)?$",
            expand=False,
        )
        if thousands is not None:
            numbers = numbers.str.replace(thousands, "", regex=False)
        if decimal is None:
            commas = numbers.str.contains(",", regex=False, na=False)
            points = numbers.str.contains(".", regex=False, na=False)
            decimal = "," if commas.sum() > points.sum() else "."
        if decimal == ",":
            numbers = numbers.str.replace(",", ".", regex=False)
        result = pd.to_numeric(numbers, errors="coerce")
    if missing is not None:
        result = result.mask(result == missing)
    return result.astype(float)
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


def build_data_card(objective: str, file_paths: list[str]) -> tuple[str, dict]:
    """Return the LLM's data card and the pandas settings for read_table().

    The function follows seven steps:

    1. Find ``data_dictionary.csv`` and keep its content unchanged.
    2. Inspect every other attached CSV file.
    3. Detect each file's separator and decimal convention.
    4. Report its dimensions and physical column names.
    5. Include its first two or three raw data rows.
    6. Identify observed placeholders and missing-value rules from the objective.
    7. Match each rule to a column using the data dictionary.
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
    # A general declaration applies to all columns. Numeric rules below are column-specific.
    declared = re.findall(r"""\bMissing values are written ['"]([^'"]+)['"](?=[.;]|$)""", objective, re.I)
    csv_settings = {}
    descriptions = {}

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
        # Detect each format once for both the data card and read_table().
        values = [cell.strip() for row in data_rows for cell in row]
        decimal_format = _detect_decimal_format(values)
        observed = {value for value in values if value.lower() in MISSING_TOKENS}
        markers = sorted(DEFAULT_MARKERS | observed | set(declared))
        csv_settings[path.name] = {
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
    "Available functions (already defined in the Python runner):\n"
    "- read_table('file.csv') returns a pandas DataFrame, sets the CSV separator and "
    "decimal mark automatically, and recognizes ordinary missing tokens.\n"
    "- num(df['column']) returns a numeric Series including for unit-suffixed values. "
    "It accepts decimal=',' and missing=-1 when specified. Missing values become NaN. "
    "Percent values stay in percentage points.\n\n"
)

TABLE_STEPS = (
    "Use the dictionary to select the exact physical columns for each file. "
    "Use num() on the columns used for numerical filters and computations. "
    "Apply the specified missing and deduplication rules to relevant columns. "
    "For joins, normalize key case as requested before merging on explicit columns. "
    "For dates, use pd.to_datetime with the stated date format. "
    "Apply filters before aggregation and round only the final answer."
)

FIT_STEPS = (
    "Use the dictionary to map features, target, filters and row identifiers "
    "to the exact physical columns. Select only the requested features in the same "
    "order for both files. Convert those columns with num() and drop missing rows "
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


# Program recovery and execution (agent_core/executor.py)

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
        code = build_csv_helpers(csv_settings) + "\n" + code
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

    def __init__(self, log_model_io: bool = False):
        self.log_model_io = log_model_io
        self.last_batch_log: list[dict] = []
        self.llm = load_llm(MODEL_ID)

    def solve(self, tasks: list[dict]) -> list[dict]:
        """Orchestrates all the pipeline to return one numeric answer per task in the original order."""
        clock = Clock(seconds=40.0, margin=SAFETY_MARGIN_S)
        self.last_batch_log = []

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
                # Make out the type of question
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

        # Reserve these seconds for running and validating the programs after generation.
        generation_time = clock.left() - EXECUTION_RESERVE_S
        if not conversations or generation_time <= 0:
            return answers

        # If activated save the generated llm prompt to logs in order to improve/debug the system
        if self.log_model_io:
            self.last_batch_log = [
                {"id": tasks[index]["id"], "messages": messages, "reply": None}
                for index, messages in zip(task_indices, conversations)
            ]

        # Lunch LLM call for the 8 tasks in parallel
        try:
            replies = self.generate_programs(conversations, max_time=generation_time)
        except Exception:
            return answers

        # If activated save the generated python code to logs in order to improve/debug the system
        for record, reply in zip(self.last_batch_log, replies):
            record["reply"] = reply

        if clock.left() <= 0:
            return answers

        # Lunch code execution by batches of 3
        workers = ThreadPoolExecutor(max_workers=MAX_WORKERS)
        try:

            pending = {} # Keep each submitted job linked to its original task index.
            for index, reply in zip(task_indices, replies):
                if reply.strip():
                    future = workers.submit(
                        _execute_answer, reply, tasks[index]["files"], clock, csv_settings_by_index.get(index)
                    )
                    pending[future] = index
                    # future holds a Python Future object. It’s a handle for one submitted job. The job’s numeric answer is available later through future.result().

            logs_by_index = dict(zip(task_indices, self.last_batch_log))

            # Wait for the jobs within the time left in this solve() call.
            finished, _ = wait(pending, timeout=max(0.0, clock.left()))
            for future in finished:
                index = pending[future]
                record = logs_by_index.get(index)
                try:
                    answer = future.result()
                except Exception as error:
                    if record is not None:
                        record["error"] = f"{type(error).__name__}: {error}"
                else:
                    answers[index]["answer"] = answer
                    if record is not None:
                        record["result"] = answer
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
