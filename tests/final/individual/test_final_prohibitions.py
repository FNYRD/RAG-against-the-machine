"""Prohibitions 1 to 7: what the project must never do.

Project names to import (added by the work agent): ChunkerMachine,
ChunkTextInput, INDEXED_EXTENSIONS.
"""
import ast
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from final_helpers import (
    CORPUS, LORA_MD, ROOT, Argument, Finished, ServerProcess, Started,
    Workspace, answered, free_port, imported_names, plain_strings, results,
    source, src_trees, unanswered)
from src.indexing.chunking.registry import ChunkerMachine
from src.shared.defaults import INDEXED_EXTENSIONS
from src.shared.models import ChunkTextInput

GOOD: Dict[str, Any] = source(LORA_MD, 0, 100)


# Prohibition 1: never the moulinette.

@pytest.mark.row("prohibitions", 1)
def test_the_code_never_imports_or_calls_the_moulinette() -> None:
    """Prohibitions 1: no import, name or text of a command in src/."""
    used: List[str] = [
        path for path, tree in src_trees().items()
        if "moulinette" in " ".join(
            imported_names(tree) + plain_strings(tree)
            + [node.id for node in ast.walk(tree)
               if isinstance(node, ast.Name)]).lower()]
    assert used == []


@pytest.mark.row("prohibitions", 1)
def test_the_moulinette_is_not_a_dependency() -> None:
    """Prohibitions 1: pyproject.toml does not name it."""
    assert "moulinette" not in (ROOT / "pyproject.toml").read_text().lower()


@pytest.mark.row("prohibitions", 1)
def test_evaluate_works_without_the_moulinette(indexed: Workspace) -> None:
    """Spec point 4.6: own recall, in a folder that has no moulinette."""
    done: Finished = indexed.cli(
        "evaluate", "--student_search_results_path",
        indexed.write_json("in/found.json", results({"lora": [GOOD]})),
        "--dataset_path",
        indexed.write_json("in/truth.json", answered({"lora": [GOOD]})))
    assert "Recall@10: 1.000" in done.stdout


# Prohibition 2: no source wider than 2000 characters.

@pytest.mark.row("prohibitions", 2)
@pytest.mark.parametrize("size", ["2001", "3000", "0", "-5"])
def test_index_rejects_a_size_out_of_range(
        fresh: Workspace, size: str) -> None:
    """Spec point 4.1 case 1: message, exit 1 and nothing indexed."""
    done: Finished = fresh.cli("index", "--max_chunk_size", size)
    assert done.returncode == 1
    assert "max_chunk_size must be between 1 and 2000" in done.stderr
    assert not fresh.processed.exists()


@pytest.mark.row("prohibitions", 2)
@pytest.mark.parametrize("size", ["1", "2000"])
def test_index_accepts_both_limits(fresh: Workspace, size: str) -> None:
    """Spec point 4.1 case 1: 1 and 2000 are inside."""
    done: Finished = fresh.cli("index", "--max_chunk_size", size)
    assert done.returncode == 0, done.stderr


@pytest.mark.row("prohibitions", 2)
def test_no_source_of_a_hard_corpus_is_wider_than_2000(
        fresh: Workspace) -> None:
    """Prohibitions 2: minified lines, tables and huge docstrings."""
    fresh.write(f"{CORPUS}/vllm/table.py",
                "adapter = [" + "'adapter', " * 1500 + "]\n")
    fresh.write(f"{CORPUS}/vllm/doc.py",
                'def f():\n    """' + "adapter " * 1200 + '"""\n')
    fresh.write(f"{CORPUS}/docs/table.md",
                "| adapter | value |\n|---|---|\n" + "| adapter | 1 |\n" * 500)
    fresh.write(f"{CORPUS}/LICENSE.txt", "adapter" + "-adapter" * 1500)
    assert fresh.index().returncode == 0
    found: List[Dict[str, Any]] = fresh.search("adapter", 9999)
    widths: List[int] = [
        one["last_character_index"] - one["first_character_index"]
        for one in found]
    assert len(widths) > 20
    assert 0 < min(widths) and max(widths) <= 2000


@pytest.mark.row("prohibitions", 2)
def test_answer_dataset_removes_a_source_of_2001(
        indexed: Workspace) -> None:
    """Spec point 4.5 case 8: 2000 stays in the output, 2001 does not."""
    done: Finished = indexed.cli(
        "answer_dataset", "--student_search_results_path",
        indexed.write_json("in/found.json", results({"lora": [
            source(LORA_MD, 0, 2001), source(LORA_MD, 0, 2000)]})),
        "--save_directory", "out", timeout=900)
    assert done.returncode == 0, done.stderr
    kept = indexed.saved(done)["search_results"][0]["retrieved_sources"]
    assert kept == [source(LORA_MD, 0, 2000)]


@pytest.mark.row("prohibitions", 2)
def test_evaluate_rejects_a_source_of_2001(indexed: Workspace) -> None:
    """Spec point 4.6 case 6: the source is named, without a report."""
    done: Finished = indexed.cli(
        "evaluate", "--student_search_results_path",
        indexed.write_json("in/found.json", results(
            {"lora": [source(LORA_MD, 5, 2006)]})),
        "--dataset_path",
        indexed.write_json("in/truth.json", answered({"lora": [GOOD]})),
        "--report_dir", "reports")
    assert done.returncode == 1
    assert LORA_MD in done.stderr and "Recall@" not in done.stdout
    assert not list((indexed.root / "reports").glob("*.json"))


@pytest.mark.row("prohibitions", 2)
def test_the_real_corpus_never_gives_a_wider_chunk() -> None:
    """Prohibitions 2: every .md and .txt of vLLM cut at 2000."""
    machine: ChunkerMachine = ChunkerMachine()
    widest: int = 0
    for path in sorted((ROOT / CORPUS).rglob("*")):
        if path.suffix not in (".md", ".txt") or not path.is_file():
            continue
        text: str = path.read_bytes().decode("utf-8", "ignore")
        for chunk in machine.chunk_text(ChunkTextInput(
                text=text, file_path=str(path), max_chunk_size=2000)):
            widest = max(widest, len(chunk.text))
    assert 0 < widest <= 2000


# Prohibition 3: no hard-coded path.

@pytest.mark.row("prohibitions", 3)
def test_paths_are_written_only_in_the_defaults() -> None:
    """Prohibitions 3: no data path outside src/shared/defaults.py."""
    fixed: List[str] = [
        f"{path}: {text}" for path, tree in src_trees().items()
        if path != "src/shared/defaults.py"
        for text in plain_strings(tree)
        if re.match(r"(\./)?(data|logs)/|/(Users|home|goinfre|tmp)/", text)]
    assert fixed == []


@pytest.mark.row("prohibitions", 3)
def test_every_folder_can_be_changed(fresh: Workspace) -> None:
    """Prohibitions 3: with other folders, no default one is created."""
    fresh.raw.rename(fresh.root / "corpus")
    (fresh.root / "data").rmdir()
    fresh.write_json("in/lora.json", unanswered("adapter", ""))
    lines: List[List[str]] = [
        ["index", "--raw_dir", "corpus", "--processed_dir", "store"],
        ["search", "adapter", "--k", "1", "--processed_dir", "store",
         "--save_directory", "found"],
        ["search_dataset", "--dataset_path", "in/lora.json", "--k", "1",
         "--processed_dir", "store", "--save_directory", "found"]]
    codes: List[int] = [
        fresh.cli(*line, "--log_dir", "records").returncode
        for line in lines]
    fresh.processed = fresh.root / "store"
    fresh.stop_background()
    assert codes == [0, 0, 0]
    assert not (fresh.root / "data").exists()
    assert not fresh.logs.exists()


@pytest.mark.row("prohibitions", 3)
def test_a_folder_with_spaces_and_accents_works(fresh: Workspace) -> None:
    """Prohibitions 3: any folder name of the evaluator is valid."""
    done: Finished = fresh.cli("index", "--processed_dir", "mi índice 42")
    assert done.returncode == 0, done.stderr
    fresh.processed = fresh.root / "mi índice 42"
    fresh.stop_background()
    found: Finished = fresh.cli("search", "adapter", "--k", "1",
                                "--processed_dir", "mi índice 42")
    assert found.returncode == 0, found.stderr


# Prohibition 4: no data in the repository.

def _git(*args: str) -> "subprocess.CompletedProcess[str]":
    """Run a read-only git command in the repository."""
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=60)


@pytest.mark.row("prohibitions", 4)
def test_git_tracks_no_data() -> None:
    """Prohibitions 4: nothing under data/, logs/ or the subject."""
    listed: str = _git("ls-files", "data", "logs",
                       "core_projects_files").stdout
    assert listed == ""


@pytest.mark.row("prohibitions", 4)
def test_git_tracks_no_model_or_index() -> None:
    """Prohibitions 4: no weights, vectors, run logs or subject PDF."""
    tracked: List[str] = [
        path for path in _git("ls-files").stdout.splitlines()
        if re.search(r"\.(safetensors|bin|pt|pth|gguf|onnx|npy|jsonl)$"
                     r"|subject.*\.pdf$|moulinette", path)]
    assert tracked == []


@pytest.mark.row("prohibitions", 4)
@pytest.mark.parametrize("path", [
    "data/raw/vllm-0.10.1/README.md", "data/processed/ACTIVE",
    "data/output/search_results/a.json", "logs/index_2026.jsonl",
    "core_projects_files/moulinette-ubuntu"])
def test_git_ignores_what_the_evaluator_generates(path: str) -> None:
    """Prohibitions 4: git add . would not add these files."""
    assert _git("check-ignore", "--no-index", path).returncode == 0


# Prohibition 5: never an unhandled traceback.

BROKEN: Dict[str, bytes] = {
    "empty.json": b"",
    "malformed.json": b'{"rag_questions": [\n  {"question": "LoRA",}\n]}',
    "other.json": b'{"questions": []}',
    "list.json": b"[]",
    "types.json": b'{"rag_questions": "a", "search_results": 1, "k": "5"}',
    "latin1.json": b'{"rag_questions": [{"question": "caf\xe9"}]}',
    "nested.json": b"[" * 100000,
}
TARGETS: List[List[str]] = [
    ["search_dataset", "--k", "2", "--save_directory", "out",
     "--dataset_path"],
    ["answer_dataset", "--save_directory", "out",
     "--student_search_results_path"],
    ["evaluate", "--report_dir", "out", "--dataset_path", "in/truth.json",
     "--student_search_results_path"],
    ["evaluate", "--report_dir", "out", "--student_search_results_path",
     "in/found.json", "--dataset_path"],
]


def _assert_clean_error(work: Workspace, done: Finished) -> None:
    """Check exit 1, an error line, no traceback and no output."""
    assert done.returncode == 1, done.stderr
    assert "error: " in done.stderr
    assert "Traceback" not in done.stderr + done.stdout
    assert not list((work.root / "out").glob("*"))


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("name", [*BROKEN, "missing.json", "folder"])
@pytest.mark.parametrize("line", TARGETS)
def test_a_broken_input_file_is_a_clear_error(
        indexed: Workspace, line: List[str], name: str) -> None:
    """Spec points 4.3, 4.5 and 4.6: the cases of a wrong file."""
    indexed.write_json("in/truth.json", answered({"lora": [GOOD]}))
    indexed.write_json("in/found.json", results({"lora": [GOOD]}))
    (indexed.root / "in/folder").mkdir()
    for broken, content in BROKEN.items():
        (indexed.root / "in" / broken).write_bytes(content)
    done: Finished = indexed.cli(*line, f"in/{name}")
    _assert_clean_error(indexed, done)
    if name == "malformed.json":
        assert re.search(r"line 2\b.*column \d+", done.stderr)


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("option, value", [
    ("--k", "five"), ("--k", "2.5"), ("--k", "True"), ("--k", "[2]"),
    ("--k", "None"), ("--k", "")])
def test_a_k_of_another_type_names_the_option(
        indexed: Workspace, option: str, value: str) -> None:
    """Spec point 4: one error line that names the option, exit 1."""
    done: Finished = indexed.cli("search", "adapter", option, value,
                                 "--save_directory", "out")
    _assert_clean_error(indexed, done)
    assert re.search(r"error: .*\bk\b", done.stderr)


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("value", ["big", "99.5", "True", "[500]"])
def test_a_chunk_size_of_another_type_names_the_option(
        fresh: Workspace, value: str) -> None:
    """Spec point 4: the same rule for --max_chunk_size."""
    done: Finished = fresh.cli("index", "--max_chunk_size", value)
    _assert_clean_error(fresh, done)
    assert "max_chunk_size" in done.stderr
    assert not fresh.processed.exists()


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("command", ["search", "answer"])
@pytest.mark.parametrize("query, k, message", [
    ("", "2", "query must not be empty"),
    (" \t ", "2", "query must not be empty"),
    ("zzqqxx", "2", "no indexed term matches the query"),
    ("adapter", "-2", "k must be >= 0")])
def test_a_bad_query_has_the_message_of_the_spec(
        indexed: Workspace, command: str, query: str, k: str,
        message: str) -> None:
    """Spec points 4.2 cases 2, 3 and 5, and 4.4 cases 1 and 2."""
    done: Finished = indexed.cli(command, query, "--k", k)
    _assert_clean_error(indexed, done)
    assert message in done.stderr


@pytest.mark.row("prohibitions", 5)
def test_answer_with_k_0_is_rejected(indexed: Workspace) -> None:
    """Spec point 4.4 case 3: no context, no answer."""
    done: Finished = indexed.cli("answer", "adapter", "--k", "0")
    _assert_clean_error(indexed, done)
    assert "k must be >= 1 for answer" in done.stderr


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("line", [
    ["search", "adapter", "--k", "2"], ["answer", "adapter", "--k", "2"],
    ["search_dataset", "--dataset_path", "in/lora.json", "--k", "2",
     "--save_directory", "out"]])
def test_without_an_index_every_command_says_run_index_first(
        fresh: Workspace, line: List[str]) -> None:
    """Spec point 4.2 case 1: index never run."""
    fresh.write_json("in/lora.json", unanswered("adapter"))
    done: Finished = fresh.cli(*line)
    _assert_clean_error(fresh, done)
    assert "run index first" in done.stderr


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("raw", ["missing", "empty", "images", "a_file"])
def test_index_without_a_corpus_is_a_clear_error(
        indexed: Workspace, raw: str) -> None:
    """Spec point 4.1 case 2: the previous index is left untouched."""
    (indexed.root / "empty").mkdir()
    (indexed.root / "images").mkdir()
    (indexed.root / "images/logo.png").write_bytes(b"\x89PNG")
    indexed.write("a_file", "text")
    done: Finished = indexed.cli("index", "--raw_dir", raw)
    _assert_clean_error(indexed, done)
    assert f"{raw} not found or empty" in done.stderr
    assert indexed.active() == "v1_2000"


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("line", [
    ["search", "adapter", "--k", "2", "--save_directory", "taken"],
    ["search", "adapter", "--k", "2", "--save_directory", "locked"],
    ["search_dataset", "--dataset_path", "in/lora.json", "--k", "2",
     "--save_directory", "taken"],
    ["search_dataset", "--dataset_path", "in/lora.json", "--k", "2",
     "--save_directory", "locked/deep"],
    ["answer_dataset", "--student_search_results_path", "in/found.json",
     "--save_directory", "locked"],
    ["index", "--processed_dir", "locked/store"],
    ["evaluate", "--student_search_results_path", "in/found.json",
     "--dataset_path", "in/truth.json", "--report_dir", "taken"]])
def test_an_output_folder_that_cannot_be_used_is_a_clear_error(
        indexed: Workspace, line: List[str]) -> None:
    """Spec point 4.3 case 8: an existing file or a locked folder."""
    indexed.write("taken", "a file")
    indexed.write_json("in/lora.json", unanswered("adapter"))
    indexed.write_json("in/truth.json", answered({"lora": [GOOD]}))
    indexed.write_json("in/found.json", results({"lora": [GOOD]}))
    locked: Path = indexed.root / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        done: Finished = indexed.cli(*line)
    finally:
        locked.chmod(0o700)
    _assert_clean_error(indexed, done)


@pytest.mark.row("prohibitions", 5)
def test_files_that_cannot_be_read_only_give_a_warning(
        fresh: Workspace) -> None:
    """Spec point 4.1 case 18: each one is named, the rest indexed."""
    locked_file: Path = fresh.write(f"{CORPUS}/docs/private.md", "adapter")
    locked_folder: Path = fresh.root / CORPUS / "vllm/private"
    locked_folder.mkdir()
    locked_file.chmod(0o000)
    locked_folder.chmod(0o000)
    try:
        done: Finished = fresh.index()
    finally:
        locked_file.chmod(0o600)
        locked_folder.chmod(0o700)
    assert done.returncode == 0
    assert "docs/private.md" in done.stderr
    assert "vllm/private" in done.stderr
    assert "Traceback" not in done.stderr


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("command", ["search", "answer"])
def test_a_query_that_is_not_utf8_never_ends_in_a_traceback(
        indexed: Workspace, command: str) -> None:
    """Prohibitions 5: a terminal in latin-1 sends the byte E9."""
    line: List[Argument] = [command, b"adapter caf\xe9", "--k", "1"]
    done: Finished = indexed.cli(*line, timeout=900)
    assert done.returncode in (0, 1)
    assert "Traceback" not in done.stderr


@pytest.mark.row("prohibitions", 5)
def test_a_dataset_question_with_a_lone_surrogate_is_handled(
        indexed: Workspace) -> None:
    """Prohibitions 5: valid JSON whose text cannot be UTF-8."""
    indexed.write("in/lora.json", '{"rag_questions": [{"question_id": '
                  '"q1", "question": "adapter \\ud83d"}]}')
    done: Finished = indexed.cli(
        "search_dataset", "--dataset_path", "in/lora.json", "--k", "1",
        "--save_directory", "out")
    assert done.returncode in (0, 1)
    assert "Traceback" not in done.stderr


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("delay", [1.0, 2.0, 4.0])
def test_ctrl_c_on_index_has_no_traceback(
        indexed: Workspace, delay: float) -> None:
    """Spec point 4.1 cases 6 to 8: a complete version stays active."""
    indexed.write_many_modules(300)
    started: Started = indexed.start("index")
    time.sleep(delay)
    started.interrupt()
    done: Finished = started.finish()
    assert done.returncode in (0, 1)
    assert "Traceback" not in done.stderr
    assert not (indexed.processed / "v_writing").exists()
    assert indexed.search("adapter slots", 1)


@pytest.mark.row("prohibitions", 5)
@pytest.mark.parametrize("delay", [1.0, 3.0])
def test_ctrl_c_on_search_dataset_leaves_all_or_nothing(
        indexed: Workspace, delay: float) -> None:
    """Spec point 4.3 case 10: no traceback and no partial file."""
    dataset: str = indexed.write_json("in/lora.json", unanswered(
        *[f"adapter slots {number}" for number in range(200)]))
    started: Started = indexed.start(
        "search_dataset", "--dataset_path", dataset, "--k", "5",
        "--save_directory", "out", "--method", "hybrid")
    time.sleep(delay)
    started.interrupt()
    done: Finished = started.finish()
    assert "Traceback" not in done.stderr
    files: List[Path] = list((indexed.root / "out").glob("*"))
    assert len(files) == (1 if done.returncode == 0 else 0)


@pytest.mark.row("prohibitions", 5)
def test_ctrl_c_on_answer_has_no_traceback(indexed: Workspace) -> None:
    """Spec point 4.4 case 7: while the model loads or generates."""
    started: Started = indexed.start("answer", "adapter slots", "--k", "3")
    time.sleep(6)
    started.interrupt()
    done: Finished = started.finish(900)
    assert done.returncode in (0, 1)
    assert "Traceback" not in done.stderr


# Prohibition 6: only 127.0.0.1.

@pytest.mark.row("prohibitions", 6)
def test_the_server_listens_only_on_127_0_0_1(fresh: Workspace) -> None:
    """Prohibitions 6: the check with lsof on the running server."""
    server: ServerProcess = ServerProcess(fresh, free_port())
    try:
        shown: str = subprocess.run(
            ["lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-a", "-p",
             str(server.started.process.pid)],
            capture_output=True, text=True).stdout
    finally:
        server.kill()
    listening: List[str] = re.findall(r"TCP (\S+):\d+ \(LISTEN\)", shown)
    assert set(listening) == {"127.0.0.1"}


@pytest.mark.row("prohibitions", 6)
def test_the_ipv6_loopback_is_closed_too(fresh: Workspace) -> None:
    """Prohibitions 6: nothing answers on ::1 either."""
    server: ServerProcess = ServerProcess(fresh, free_port())
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.settimeout(5)
            code: int = probe.connect_ex(("::1", server.port))
    finally:
        server.kill()
    assert code != 0


@pytest.mark.row("prohibitions", 6)
def test_docker_publishes_only_on_127_0_0_1() -> None:
    """Prohibitions 6: every port of docker-compose.yml has the host."""
    text: str = (ROOT / "docker-compose.yml").read_text()
    ports: List[str] = re.findall(
        r"^\s*-\s*[\"']?((?:[\d.]+:)?\d+:\d+)[\"']?\s*$", text, re.M)
    assert len(ports) == 2
    assert all(port.startswith("127.0.0.1:") for port in ports)
    assert "network_mode" not in text


# Prohibition 7: only code that the user can explain.

@pytest.mark.row("prohibitions", 7)
def test_every_function_says_what_it_does() -> None:
    """Prohibitions 7: the part a test can see, private ones too."""
    silent: List[str] = [
        f"{path}:{node.lineno} {node.name}"
        for path, tree in src_trees().items() for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not (ast.get_docstring(node) or "").strip()]
    assert silent == []


@pytest.mark.row("prohibitions", 7)
def test_no_unfinished_or_pasted_text_is_left() -> None:
    """Prohibitions 7: no TODO nor sentence of an assistant in src/."""
    marks: str = (r"\b(TODO|FIXME|XXX)\b|(?i:as an ai\b|language model, i"
                  r"|here is the (updated|complete)|rest of the code)")
    left: List[str] = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / "src").rglob("*.py"))
        if re.search(marks, path.read_text())]
    assert left == []


@pytest.mark.row("prohibitions", 7)
def test_the_code_has_no_dead_private_function() -> None:
    """Prohibitions 7: code that nothing calls cannot be justified."""
    text: str = "\n".join(
        path.read_text() for path in (ROOT / "src").rglob("*.py"))
    unused: List[str] = [
        f"{path}:{node.lineno} {node.name}"
        for path, tree in src_trees().items() for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and re.fullmatch(r"_[a-z]\w*", node.name) and node.name != "_embed"
        and len(re.findall(rf"\b{node.name}\b", text)) < 2]
    assert unused == []


@pytest.mark.row("prohibitions", 2)
def test_a_text_of_exactly_2000_stays_whole() -> None:
    """Prohibitions 2: the limit itself is allowed, for each type."""
    assert set(INDEXED_EXTENSIONS) == {".py", ".md", ".txt"}
    text: str = ("word " * 400)[:1999] + "."
    chunks = ChunkerMachine().chunk_text(ChunkTextInput(
        text=text, file_path=f"{CORPUS}/requirements/a.txt",
        max_chunk_size=2000))
    assert [chunk.text for chunk in chunks] == [text]


@pytest.mark.row("prohibitions", 3)
def test_the_api_server_takes_its_processed_folder(
        indexed: Workspace) -> None:
    """Prohibitions 3: --processed_dir also on the server."""
    indexed.processed.rename(indexed.root / "store")
    server: ServerProcess = ServerProcess(
        indexed, free_port(), extra=["--processed_dir", "store"])
    try:
        body: Any = server.get("/health").body
    finally:
        server.kill()
    assert body["index_loaded"] is True
