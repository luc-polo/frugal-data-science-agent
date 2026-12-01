"""Serve cached model inference across the local sandbox boundary via private JSON files."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

REQUEST_NAME = re.compile(r"request-([a-f0-9]{32})\.json")
MAX_MESSAGE_BYTES = 1024 * 1024


def _private_directory(path: str) -> Path:
    directory = Path(path).resolve(strict=True)
    temporary = Path("/tmp").resolve()
    if directory == temporary or not directory.is_relative_to(temporary):
        raise ValueError("Use a dedicated private directory under /tmp")
    metadata = directory.stat()
    if not directory.is_dir() or metadata.st_uid != os.getuid() or metadata.st_mode & 0o077:
        raise ValueError("Use a directory owned by you with permissions 0700")
    return directory


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(value, file, allow_nan=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path):
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as file:
        payload = file.read(MAX_MESSAGE_BYTES + 1)
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError("Inference message exceeds the size limit")
    return json.loads(payload)


def _validated_request(request: dict) -> tuple[list, dict]:
    conversations = request["conversations"]
    if not isinstance(conversations, list) or not 1 <= len(conversations) <= 16:
        raise ValueError("Invalid conversation batch")
    for conversation in conversations:
        if not isinstance(conversation, list) or not 1 <= len(conversation) <= 12:
            raise ValueError("Invalid conversation")
        for message in conversation:
            if (
                not isinstance(message, dict)
                or set(message) != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or not isinstance(message["content"], str)
                or len(message["content"]) > 64_000
            ):
                raise ValueError("Invalid conversation message")

    options = request["options"]
    if set(options) != {"max_new_tokens", "temperature", "batch_size", "thinking", "max_time", "stop"}:
        raise ValueError("Invalid inference options")
    integer_ranges = {"max_new_tokens": (1, 1024), "batch_size": (1, 16)}
    for key, (minimum, maximum) in integer_ranges.items():
        if type(options[key]) is not int or not minimum <= options[key] <= maximum:
            raise ValueError(f"Invalid {key}")
    numeric_ranges = {"temperature": (0, 2), "max_time": (0, 40)}
    for key, (minimum, maximum) in numeric_ranges.items():
        if type(options[key]) not in (int, float) or not minimum <= options[key] <= maximum:
            raise ValueError(f"Invalid {key}")
    stop = options["stop"]
    if stop is not None and (
        not isinstance(stop, list) or len(stop) > 8
        or any(not isinstance(item, str) or not 1 <= len(item) <= 128 for item in stop)
    ):
        raise ValueError("Invalid stop strings")
    if type(options["thinking"]) is not bool:
        raise ValueError("Invalid thinking option")

    deadline = request["deadline"]
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("Invalid inference deadline")
    options["max_time"] = min(options["max_time"], deadline - monotonic())
    return conversations, options


class FileInferenceClient:
    def __init__(self, directory: Path, model_id: str):
        ready = _read_json(directory / "ready.json")
        if ready["model"] != model_id:
            raise ValueError("Inference worker has a different model")
        self.directory = directory

    def chat(self, conversations, max_new_tokens=512, temperature=0.0, batch_size=8,
             thinking=False, max_time=None, stop=None):
        if not conversations:
            return []
        budget = 40.0 if max_time is None else min(40.0, max_time)
        if budget <= 0:
            return [""] * len(conversations)
        request_id = uuid4().hex
        request = self.directory / f"request-{request_id}.json"
        response = self.directory / f"response-{request_id}.json"
        deadline = monotonic() + budget
        _write_json(request, {
            "conversations": conversations,
            "deadline": deadline,
            "options": {
                "max_new_tokens": max_new_tokens, "temperature": temperature,
                "batch_size": batch_size, "thinking": thinking, "max_time": budget, "stop": stop,
            },
        })
        try:
            while monotonic() <= deadline + 1.0:
                if response.is_file():
                    result = _read_json(response)
                    if "error" in result:
                        raise RuntimeError(result["error"])
                    return result["replies"]
                sleep(0.015)
            raise TimeoutError("Local inference response exceeded its deadline")
        finally:
            request.unlink(missing_ok=True)
            response.unlink(missing_ok=True)


def configure() -> None:
    """Point the sandboxed agent at the already-running inference worker."""
    import agent

    directory = _private_directory(os.environ["DSH_INFERENCE_DIR"])
    agent.load_llm = lambda model_id, device=None: FileInferenceClient(directory, model_id)


def _serve(directory: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from agent_core.config import MODEL_ID
    from dsh import cached_revision, load_llm

    if not cached_revision(MODEL_ID):
        raise RuntimeError(f"No cached snapshot for {MODEL_ID}")
    started = monotonic()
    model = load_llm(MODEL_ID, device="mps")
    ready = directory / "ready.json"
    _write_json(ready, {"model": MODEL_ID, "load_seconds": monotonic() - started, "pid": os.getpid()})
    print(f"Ready: {MODEL_ID}", flush=True)
    try:
        while not (directory / "stop").exists():
            for filename in sorted(os.listdir(directory)):
                match = REQUEST_NAME.fullmatch(filename)
                if not match:
                    continue
                request = directory / filename
                response = directory / f"response-{match[1]}.json"
                try:
                    conversations, options = _validated_request(_read_json(request))
                    request.unlink(missing_ok=True)
                    if options["max_time"] <= 0:
                        replies = [""] * len(conversations)
                    else:
                        replies = model.chat(conversations, **options)
                    _write_json(response, {"replies": replies})
                except Exception as error:
                    request.unlink(missing_ok=True)
                    print(f"Inference request failed: {error}", flush=True)
                    _write_json(response, {"error": type(error).__name__})
            sleep(0.015)
    finally:
        ready.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, help="Private inference spool directory")
    arguments = parser.parse_args()
    _serve(_private_directory(arguments.worker))
