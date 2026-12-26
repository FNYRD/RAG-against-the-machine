"""Helpers of the final tests: workspaces, processes, servers and doubles."""
import ast
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Union

import uvicorn

ROOT: Path = Path(__file__).resolve().parents[2]
CORPUS: str = "data/raw/vllm-0.10.1"
LORA_MD: str = f"{CORPUS}/docs/features/lora.md"
CONFIG_PY: str = f"{CORPUS}/vllm/config.py"
SCHEDULER_PY: str = f"{CORPUS}/vllm/core/scheduler.py"
COMMANDS: List[str] = [
    "index", "search", "search_dataset", "answer", "answer_dataset",
    "evaluate"]
Argument = Union[str, bytes]

LORA_TEXT: str = """# LoRA adapters

This document shows how to serve a LoRA adapter with vLLM on top of a base
model.

## Offline inference

Pass `enable_lora=True` to the engine and give one `LoRARequest` with each
prompt. The adapter weights are loaded once and shared by every request.

```python
llm = LLM(model="meta-llama/Llama-2-7b-hf", enable_lora=True)
outputs = llm.generate(prompts, lora_request=LoRARequest("sql", 1, path))
```

## Serving

The flag `--max-loras` sets how many adapter slots a batch can hold. The
default value is 1.
"""

QUANT_TEXT: str = """# Quantization

Quantization trades precision for a smaller memory footprint.

## Supported methods

AWQ, GPTQ and bitsandbytes checkpoints are detected from the model files.
An adapter can be combined with an AWQ checkpoint.

!!! warning
    GGUF support is experimental and under-optimized.
"""

SERVER_TEXT: str = """# OpenAI compatible server

vLLM provides an HTTP server that implements the Completions API.

## Start the server

Run `vllm serve <model>` and send requests to port 8000. An adapter is
chosen with the `model` field of the request.
"""

CONFIG_TEXT: str = '''"""Configuration classes of the engine."""
from dataclasses import dataclass


@dataclass
class LoRAConfig:
    """Settings of the adapter support."""

    max_lora_rank: int
    max_loras: int = 1

    def verify_lora_rank(self) -> None:
        """Reject an adapter rank that the engine cannot hold."""
        possible = (8, 16, 32, 64, 128, 256)
        if self.max_lora_rank not in possible:
            raise ValueError("max_lora_rank must be one of the ranks")


@dataclass
class CacheConfig:
    """Settings of the KV cache."""

    block_size: int
    gpu_memory_utilization: float = 0.9
'''

SCHEDULER_TEXT: str = '''"""Continuous batching scheduler."""
from collections import deque


class Scheduler:
    """Choose which sequence groups run in the next step."""

    def __init__(self, max_num_seqs: int) -> None:
        self.max_num_seqs = max_num_seqs
        self.waiting: deque = deque()
        self.running: deque = deque()

    def add_seq_group(self, seq_group: object) -> None:
        """Add a sequence group to the waiting queue."""
        self.waiting.append(seq_group)

    def preempt_by_recompute(self, seq_group: object) -> None:
        """Move a running group back to the waiting queue."""
        self.running.remove(seq_group)
        self.waiting.appendleft(seq_group)
'''

CMAKE_TEXT: str = """cmake_minimum_required(VERSION 3.26)
project(vllm_extensions LANGUAGES CXX)

# Choose the backend of the compiled kernels
if (VLLM_TARGET_DEVICE STREQUAL "cpu")
    include(${CMAKE_CURRENT_LIST_DIR}/cmake/cpu_extension.cmake)
else()
    find_package(Torch REQUIRED)
endif()
"""

MINI_FILES: Dict[str, str] = {
    LORA_MD: LORA_TEXT,
    f"{CORPUS}/docs/features/quantization.md": QUANT_TEXT,
    f"{CORPUS}/docs/serving/openai_server.md": SERVER_TEXT,
    CONFIG_PY: CONFIG_TEXT,
    SCHEDULER_PY: SCHEDULER_TEXT,
    f"{CORPUS}/CMakeLists.txt": CMAKE_TEXT,
    f"{CORPUS}/requirements/cpu.txt": "torch==2.7.0\ndatasets\nnumba\n",
}


class Finished(NamedTuple):
    """What a finished command left."""

    returncode: int
    stdout: str
    stderr: str


def child_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return the environment of a child process, without any GPU."""
    env: Dict[str, str] = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1",
                "TOKENIZERS_PARALLELISM": "false"})
    env.update(extra or {})
    return env


def no_model_env(empty: Path) -> Dict[str, str]:
    """Return the variables of a machine without models nor connection."""
    empty.mkdir(parents=True, exist_ok=True)
    folder: str = str(empty)
    return {"HF_HOME": folder, "HF_HUB_CACHE": folder,
            "TRANSFORMERS_CACHE": folder,
            "SENTENCE_TRANSFORMERS_HOME": folder,
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


class Started:
    """A child process in its own session, with its channels in files."""

    count: int = 0

    def __init__(self, command: List[Argument], cwd: Path,
                 env: Optional[Dict[str, str]] = None) -> None:
        """Start the command."""
        Started.count += 1
        folder: Path = cwd / ".channels"
        folder.mkdir(exist_ok=True)
        self.out: Path = folder / f"{Started.count}.out"
        self.err: Path = folder / f"{Started.count}.err"
        with self.out.open("wb") as out, self.err.open("wb") as err:
            self.process: "subprocess.Popen[bytes]" = subprocess.Popen(
                command, cwd=cwd, env=child_env(env), stdout=out,
                stderr=err, stdin=subprocess.DEVNULL,
                start_new_session=True)

    def finish(self, timeout: float = 300) -> Finished:
        """Wait for the end and return the exit code and both channels."""
        try:
            self.process.wait(timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise
        return Finished(self.process.returncode,
                        self.out.read_text(errors="replace"),
                        self.err.read_text(errors="replace"))

    def interrupt(self) -> None:
        """Send the Ctrl+C of the terminal."""
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)


class Workspace:
    """A project folder of its own: the code by link, the data apart."""

    def __init__(self, root: Path) -> None:
        """Create the folder with a link to src/."""
        self.root: Path = root
        self.raw: Path = root / "data/raw"
        self.processed: Path = root / "data/processed"
        self.logs: Path = root / "logs"
        self.elapsed: float = 0.0
        self.message: str = ""
        self.had_vectors: bool = False
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "src").exists():
            (root / "src").symlink_to(ROOT / "src")

    def write_corpus(self) -> None:
        """Write the small vLLM corpus, with an empty and a binary file."""
        for path, text in MINI_FILES.items():
            self.write(path, text)
        self.write(f"{CORPUS}/vllm/__init__.py", "")
        image: Path = self.root / CORPUS / "docs/assets/logo.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff\xfe")

    def write(self, path: str, text: str) -> Path:
        """Write one text file without changing its line breaks."""
        target: Path = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
        return target

    def write_json(self, path: str, content: Any) -> str:
        """Write one JSON file and return its relative path."""
        self.write(path, json.dumps(content))
        return path

    def write_many_modules(self, amount: int) -> None:
        """Add worker modules, so writing a version takes longer."""
        for number in range(amount):
            body: str = "\n\n".join(
                f"def worker_{number}_{step}(rank: int) -> int:\n"
                f'    """Return the shard {step} of worker {number}."""\n'
                f"    return rank * {step}" for step in range(40))
            self.write(f"{CORPUS}/vllm/worker/worker_{number}.py", body)

    def start(self, *args: Argument,
              env: Optional[Dict[str, str]] = None) -> Started:
        """Start one command of the CLI."""
        command: List[Argument] = [sys.executable, "-m", "src"]
        return Started(command + list(args), self.root, env)

    def cli(self, *args: Argument, timeout: float = 300,
            env: Optional[Dict[str, str]] = None) -> Finished:
        """Run one command of the CLI to its end."""
        return self.start(*args, env=env).finish(timeout)

    def index(self, size: int = 2000, timeout: float = 300) -> Finished:
        """Run index with the default folders."""
        return self.cli("index", "--max_chunk_size", str(size),
                        timeout=timeout)

    def active(self) -> str:
        """Return the name of the active version."""
        return (self.processed / "ACTIVE").read_text().strip()

    def vectors_file(self) -> Path:
        """Return the path of the vectors of the active version."""
        return self.processed / self.active() / "vectors.npy"

    def wait_vectors(self, timeout: float = 300) -> None:
        """Wait until the background process has added the vectors."""
        limit: float = time.monotonic() + timeout
        while not self.vectors_file().is_file():
            if time.monotonic() > limit:
                raise AssertionError("the embeddings never arrived")
            time.sleep(0.2)

    def background_pid(self) -> Optional[int]:
        """Return the pid of a live background process of this store."""
        try:
            text: str = (self.processed / "EMBEDDING.pid").read_text()
            pid: int = int(text.strip())
        except (OSError, ValueError):
            return None
        shown = subprocess.run(["ps", "-o", "command=", "-p", str(pid)],
                               capture_output=True, text=True)
        return pid if "_embed" in shown.stdout else None

    def stop_background(self) -> bool:
        """Kill the background process, as kill -9 does."""
        pid: Optional[int] = self.background_pid()
        if pid is None:
            return False
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            return False
        return True

    def events(self, command: str) -> List[Dict[str, Any]]:
        """Return every event of the run logs of one command."""
        found: List[Dict[str, Any]] = []
        for path in sorted(self.logs.glob(f"{command}_2*.jsonl")):
            for line in path.read_text().splitlines():
                found.append(json.loads(line))
        return found

    def messages(self, command: str, kind: str = "") -> str:
        """Return the logged messages of one command, joined."""
        return "\n".join(event["message"] for event in self.events(command)
                         if not kind or event["type"] == kind)

    def search(self, query: Argument, k: int,
               method: str = "lexical") -> List[Dict[str, Any]]:
        """Run search and return the sources of the file it wrote."""
        done: Finished = self.cli("search", query, "--k", str(k),
                                  "--method", method)
        assert done.returncode == 0, done.stderr
        saved: Dict[str, Any] = self.saved(done)
        sources: List[Dict[str, Any]] = (
            saved["search_results"][0]["retrieved_sources"])
        return sources

    def saved(self, done: Finished) -> Dict[str, Any]:
        """Return the content of the JSON file that a command names."""
        match = re.search(r"^Saved \w+ to (.+)$", done.stdout, re.M)
        assert match is not None, done.stdout
        content: Dict[str, Any] = json.loads(
            (self.root / match.group(1)).read_text())
        return content

    def text_of(self, cited: Dict[str, Any]) -> str:
        """Return the corpus text that one source cites."""
        raw: str = (self.root / cited["file_path"]).read_bytes().decode()
        return raw[cited["first_character_index"]:
                   cited["last_character_index"]]


def unanswered(*questions: str) -> Dict[str, Any]:
    """Return an UnansweredQuestions dataset with ids q1, q2..."""
    return {"rag_questions": [
        {"question_id": f"q{place}", "question": question}
        for place, question in enumerate(questions, 1)]}


def source(path: str, first: int, last: int) -> Dict[str, Any]:
    """Return one source as plain JSON data."""
    return {"file_path": path, "first_character_index": first,
            "last_character_index": last}


def answered(sources: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Return an AnsweredQuestions dataset from {id: correct sources}."""
    return {"rag_questions": [
        {"question_id": name, "question": f"Where is {name}?",
         "sources": correct, "answer": "In the cited file.",
         "difficulty": "easy", "is_valid": True}
        for name, correct in sources.items()]}


def results(sources: Dict[str, List[Dict[str, Any]]],
            k: int = 10, **extra: Any) -> Dict[str, Any]:
    """Return a search results file from {id: retrieved sources}."""
    return {"search_results": [
        {"question_id": name, "question": f"Where is {name}?",
         "retrieved_sources": found} for name, found in sources.items()],
        "k": k, **extra}


def iou(one: Dict[str, Any], two: Dict[str, Any]) -> float:
    """Return the intersection over union of two sources."""
    if one["file_path"] != two["file_path"]:
        return 0.0
    first: str = "first_character_index"
    last: str = "last_character_index"
    shared: int = min(one[last], two[last]) - max(one[first], two[first])
    if shared <= 0:
        return 0.0
    joined: int = (one[last] - one[first]) + (two[last] - two[first])
    return shared / (joined - shared)


def recall(found: Dict[str, Any], dataset: Dict[str, Any], n: int) -> float:
    """Compute recall@n with the definition of spec point 3."""
    by_id: Dict[str, List[Dict[str, Any]]] = {
        item["question_id"]: item["retrieved_sources"][:n]
        for item in found["search_results"]}
    shares: List[float] = []
    for question in dataset["rag_questions"]:
        correct: List[Dict[str, Any]] = question["sources"]
        top: List[Dict[str, Any]] = by_id.get(question["question_id"], [])
        if correct:
            hits: int = sum(any(iou(good, one) > 0.05 for one in top)
                            for good in correct)
            shares.append(hits / len(correct))
    return sum(shares) / len(shares)


def public_dataset(scope: str, topic: str) -> Path:
    """Return the public dataset of a scope about docs or code."""
    path: Path = (ROOT / "core_projects_files/datasets_public/public"
                  / scope / f"dataset_{topic}_public.json")
    assert path.is_file(), f"public dataset missing: {path}"
    return path


class Reply(NamedTuple):
    """One HTTP response."""

    status: int
    body: Any
    headers: Dict[str, str]


def get(port: int, route: str, timeout: float = 120,
        **params: Any) -> Reply:
    """Send one GET request to 127.0.0.1 and read its JSON body."""
    url: str = f"http://127.0.0.1:{port}{route}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as answer:
            return Reply(answer.status, json.loads(answer.read()),
                         {k.lower(): v for k, v in answer.headers.items()})
    except urllib.error.HTTPError as error:
        with error:
            return Reply(error.code, json.loads(error.read()),
                         {k.lower(): v for k, v in error.headers.items()})


def free_port() -> int:
    """Return a port of 127.0.0.1 that is free now."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


def wait_health(port: int, alive: Callable[[], bool]) -> None:
    """Wait until GET /health answers on that port."""
    limit: float = time.monotonic() + 120
    while time.monotonic() < limit and alive():
        try:
            get(port, "/health", timeout=5)
            return
        except (OSError, ValueError):
            time.sleep(0.1)
    raise AssertionError(f"the server never answered on port {port}")


class ServerProcess:
    """The real API server, started by its own entry point."""

    def __init__(self, work: Workspace, port: int,
                 answers_on: Optional[int] = None,
                 extra: Optional[List[str]] = None) -> None:
        """Start the server and wait until it answers."""
        self.port: int = answers_on or port
        command: List[Argument] = [
            sys.executable, "-m", "src.api.server", "--port", str(port)]
        command += extra or []
        self.started: Started = Started(command, work.root)
        try:
            wait_health(self.port, self.alive)
        except AssertionError:
            self.kill()
            raise

    def alive(self) -> bool:
        """Tell whether the server is still running."""
        return self.started.process.poll() is None

    def get(self, route: str, timeout: float = 300, **params: Any) -> Reply:
        """Send one request to this server."""
        return get(self.port, route, timeout, **params)

    def close(self) -> Finished:
        """Press Ctrl+C once and wait for the end."""
        self.started.interrupt()
        return self.started.finish(300)

    def kill(self) -> None:
        """End the server if it is still running."""
        if self.alive():
            self.started.process.kill()
            self.started.process.wait()


class ServerThread:
    """The FastAPI app served by uvicorn inside the test process."""

    def __init__(self, app: Any) -> None:
        """Serve the app on a free port."""
        self.port: int = free_port()
        self.server: uvicorn.Server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=self.port, log_level="critical"))
        self.thread: threading.Thread = threading.Thread(
            target=self.server.run, daemon=True)
        self.thread.start()
        wait_health(self.port, self.thread.is_alive)

    def get(self, route: str, timeout: float = 60, **params: Any) -> Reply:
        """Send one request to this server."""
        return get(self.port, route, timeout, **params)

    def close(self) -> None:
        """Stop the server."""
        self.server.should_exit = True
        self.thread.join(30)


class FakeGenerator:
    """Double of the Generator interface: no model, every call recorded."""

    def __init__(self) -> None:
        """Prepare a double that answers at once."""
        self.context_tokens: int = 40960
        self.tokens_per_source: int = 10
        self.reply: str = "The flag sets the adapter slots."
        self.failure: Optional[BaseException] = None
        self.loads: int = 0
        self.prompts: List[str] = []
        self.instructions: List[str] = []
        self.entered: threading.Event = threading.Event()
        self.release: threading.Event = threading.Event()
        self.release.set()

    def count_tokens(self, instructions: str, content: str) -> int:
        """Count a fixed number of tokens for each source block."""
        blocks: List[str] = re.findall(r"^Source \d+: ", content, re.M)
        return self.tokens_per_source * len(blocks)

    def generate(self, instructions: str, content: str) -> str:
        """Record the prompt and return the prepared reply."""
        self.instructions.append(instructions)
        self.prompts.append(content)
        self.entered.set()
        self.release.wait(60)
        if self.failure is not None:
            raise self.failure
        return self.reply


def src_trees() -> Dict[str, ast.Module]:
    """Return the syntax tree of every file of src/, by relative path."""
    return {str(path.relative_to(ROOT)): ast.parse(path.read_text())
            for path in sorted((ROOT / "src").rglob("*.py"))}


def plain_strings(tree: ast.Module) -> List[str]:
    """Return the string constants of a file that are not docstrings."""
    skipped: List[int] = [
        id(node.value) for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value,
                                                     ast.Constant)]
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str) and id(node) not in skipped]


def imported_names(tree: ast.Module) -> List[str]:
    """Return every imported module and name, as dotted text."""
    names: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names += [f"{node.module or ''}.{alias.name}"
                      for alias in node.names]
    return names


def copy_workspace(origin: Workspace, target: Path) -> Workspace:
    """Copy a workspace without its logs."""
    shutil.copytree(origin.root, target, symlinks=True,
                    ignore=shutil.ignore_patterns("logs", ".channels",
                                                  "EMBEDDING.pid"))
    return Workspace(target)
