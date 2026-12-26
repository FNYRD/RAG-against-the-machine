"""Constraints 4, 5 and 6: the Fire CLI, the data models and the server.

Project names to import (added by the work agent): MinimalSource,
RagDataset, StudentSearchResults, StudentSearchResultsAndAnswer,
reserve_port.
"""
import json
import re
import socket
import subprocess
import sys
from typing import Any, Dict, List

import pytest
from pydantic import ValidationError

from final_helpers import (
    COMMANDS, LORA_MD, ROOT, Finished, ServerProcess, Started, Workspace,
    answered, free_port, imported_names, results, source, src_trees,
    unanswered)
from src.api.server import reserve_port
from src.shared.models import (
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)

GOOD: Dict[str, Any] = source(LORA_MD, 0, 100)


@pytest.mark.row("constraints", 4)
@pytest.mark.parametrize("command", COMMANDS)
def test_each_command_answers_to_help(
        fresh: Workspace, command: str) -> None:
    """Constraints 4: the six commands answer to --help."""
    done: Finished = fresh.cli(command, "--help")
    assert done.returncode == 0
    assert command in done.stdout + done.stderr


@pytest.mark.row("constraints", 4)
def test_the_hidden_command_is_not_listed(fresh: Workspace) -> None:
    """Block cli: _embed does not appear in the help of Fire."""
    done: Finished = fresh.cli("--help")
    assert "_embed" not in done.stdout + done.stderr


@pytest.mark.row("constraints", 4)
@pytest.mark.parametrize("line", [
    ["reindex"], ["search", "adapter"],
    ["search", "adapter", "--k", "2", "--top", "3"],
    ["search_dataset", "--k", "2"]])
def test_a_usage_error_exits_2_and_runs_nothing(
        indexed: Workspace, line: List[str]) -> None:
    """Block cli: the usage errors of Fire keep their exit code 2."""
    done: Finished = indexed.cli(*line)
    assert done.returncode == 2
    assert "Traceback" not in done.stderr
    assert not (indexed.root / "data/output").exists()


@pytest.mark.row("constraints", 4)
@pytest.mark.parametrize("query", [
    "adapter, slots", "123 adapter", "adapter#slots", "[adapter]",
    "{'adapter': 1}", "\"adapter\"", "adapter=True", "(adapter,)"])
def test_the_query_arrives_exactly_as_typed(
        indexed: Workspace, query: str) -> None:
    """Block cli: Fire never turns a query into another type."""
    done: Finished = indexed.cli("search", query, "--k", "1")
    assert done.returncode == 0, done.stderr
    saved: Dict[str, Any] = indexed.saved(done)
    assert saved["search_results"][0]["question"] == query


@pytest.mark.row("constraints", 4)
def test_a_path_that_looks_like_a_number_is_a_path(
        indexed: Workspace) -> None:
    """Block cli: --save_directory 2026 is the folder 2026."""
    done: Finished = indexed.cli("search", "adapter", "--k", "1",
                                 "--save_directory", "2026")
    assert done.returncode == 0, done.stderr
    assert len(list((indexed.root / "2026").glob("*.json"))) == 1


@pytest.mark.row("constraints", 4)
def test_search_dataset_shows_a_progress_bar(indexed: Workspace) -> None:
    """Constraints 4: tqdm on the long operations, on stderr."""
    done: Finished = indexed.cli(
        "search_dataset", "--dataset_path",
        indexed.write_json("in/lora.json", unanswered("adapter", "slots")),
        "--k", "1", "--save_directory", "out")
    assert re.search(r"100%\|.*2/2", done.stderr)


@pytest.mark.row("constraints", 4)
def test_the_exact_line_of_the_subject_runs() -> None:
    """Constraints 4: uv run python -m src, from the repository root."""
    done = subprocess.run(
        ["uv", "run", "python", "-m", "src", "index", "--help"], cwd=ROOT,
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0
    assert "max_chunk_size" in done.stdout + done.stderr


@pytest.mark.row("constraints", 5)
def test_search_dataset_keeps_every_field_of_the_spec(
        indexed: Workspace) -> None:
    """Spec point 4.3: with the hashes and settings of the search."""
    dataset: str = indexed.write_json("in/lora.json", unanswered("adapter"))
    saved: Dict[str, Any] = indexed.saved(indexed.cli(
        "search_dataset", "--dataset_path", dataset, "--k", "2",
        "--save_directory", "out"))
    StudentSearchResults.model_validate(saved)
    cited = {one["file_path"] for one in
             saved["search_results"][0]["retrieved_sources"]}
    assert set(saved["file_hashes"]) == cited
    assert [saved[name] for name in (
        "k", "index_version", "max_chunk_size", "method",
        "processed_dir")] == [2, "v1_2000", 2000, "lexical",
                              "data/processed"]


@pytest.mark.row("constraints", 5)
def test_the_question_ids_of_the_dataset_are_kept_in_order(
        indexed: Workspace) -> None:
    """Spec point 4.3 case 2: also the skipped questions stay."""
    dataset: str = indexed.write_json(
        "in/lora.json", unanswered("adapter", "  ", "zzqqxx", "slots"))
    saved: Dict[str, Any] = indexed.saved(indexed.cli(
        "search_dataset", "--dataset_path", dataset, "--k", "1",
        "--save_directory", "out"))
    assert [(one["question_id"], len(one["retrieved_sources"]))
            for one in saved["search_results"]] == [
                ("q1", 1), ("q2", 0), ("q3", 0), ("q4", 1)]


@pytest.mark.row("constraints", 5)
@pytest.mark.parametrize("field, value", [
    ("first_character_index", "0"), ("first_character_index", True),
    ("last_character_index", 100.0), ("last_character_index", None),
    ("file_path", 5), ("file_path", None)])
def test_a_source_field_is_never_converted(field: str, value: Any) -> None:
    """Spec point 4.9 rule 1: another type is an error."""
    with pytest.raises(ValidationError):
        MinimalSource.model_validate_json(json.dumps({**GOOD, field: value}))


@pytest.mark.row("constraints", 5)
@pytest.mark.parametrize("first, last", [(10, 5), (7, 7), (0, 90000)])
def test_no_range_makes_a_file_invalid(first: int, last: int) -> None:
    """Spec point 4.9 rule 4: the range is judged later, not on read."""
    read = MinimalSource.model_validate(source(LORA_MD, first, last))
    assert read.has_valid_range() is False


@pytest.mark.row("constraints", 5)
def test_the_extra_fields_of_the_official_datasets_are_ignored() -> None:
    """Spec point 4.9 rule 2: difficulty and is_valid."""
    read = RagDataset.model_validate(answered({"lora": [GOOD]}))
    assert "difficulty" not in read.model_dump()["rag_questions"][0]


@pytest.mark.row("constraints", 5)
@pytest.mark.parametrize("missing", ["sources", "answer"])
def test_a_half_answered_question_rejects_the_dataset(missing: str) -> None:
    """Spec point 4.9 rule 3: it must be a complete AnsweredQuestion."""
    data: Dict[str, Any] = answered({"lora": [GOOD], "awq": [GOOD]})
    del data["rag_questions"][1][missing]
    with pytest.raises(ValidationError):
        RagDataset.model_validate_json(json.dumps(data))


@pytest.mark.row("constraints", 5)
def test_a_question_without_id_gets_a_new_one() -> None:
    """Spec point 4.9: question_id has a uuid by default."""
    read = RagDataset.model_validate(
        {"rag_questions": [{"question": "a"}, {"question": "a"}]})
    ids: List[str] = [one.question_id for one in read.rag_questions]
    assert ids[0] != ids[1]


@pytest.mark.row("constraints", 5)
def test_answer_dataset_writes_its_model(indexed: Workspace) -> None:
    """Spec point 4.5 cases 2 and 9: valid also empty, with its k."""
    path: str = indexed.write_json("in/found.json", results({}, k=7))
    done: Finished = indexed.cli(
        "answer_dataset", "--student_search_results_path", path,
        "--save_directory", "out")
    assert done.returncode == 0, done.stderr
    saved: Dict[str, Any] = indexed.saved(done)
    StudentSearchResultsAndAnswer.model_validate(saved)
    assert saved == {"search_results": [], "k": 7}


def _bad_start(work: Workspace, port: str) -> Finished:
    """Start the server with a port that it must reject."""
    return Started([sys.executable, "-m", "src.api.server", "--port", port],
                   work.root).finish(120)


@pytest.mark.row("constraints", 6)
@pytest.mark.parametrize("port", [
    "abc", "70000", "65536", "1023", "0", "-1", "1024.5", "True"])
def test_a_port_that_is_not_valid_is_rejected(
        fresh: Workspace, port: str) -> None:
    """Block api server: only a whole number from 1024 to 65535."""
    done: Finished = _bad_start(fresh, port)
    assert done.returncode == 1
    assert "error: " in done.stderr
    assert "Traceback" not in done.stderr


@pytest.mark.row("constraints", 6)
def test_health_answers_on_the_given_port(fresh: Workspace) -> None:
    """Constraints 6: --port and GET /health, served with uvicorn."""
    server: ServerProcess = ServerProcess(fresh, free_port())
    try:
        reply = server.get("/health")
    finally:
        server.kill()
    assert reply.status == 200
    assert reply.headers["server"] == "uvicorn"


@pytest.mark.row("constraints", 6)
def test_a_busy_port_moves_the_server_to_the_next(fresh: Workspace) -> None:
    """Block api server: with the port in use, the next free one."""
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port: int = busy.getsockname()[1]
        free = reserve_port(port)
        assert free is not None
        with free:
            following: int = free.getsockname()[1]
        assert following > port
        server: ServerProcess = ServerProcess(fresh, port, following)
        server.kill()


@pytest.mark.row("constraints", 6)
def test_the_last_port_in_use_leaves_no_free_port(fresh: Workspace) -> None:
    """Block api server: 65535 busy, "error: no free port" and exit 1."""
    taken = reserve_port(65535)
    try:
        done: Finished = _bad_start(fresh, "65535")
    finally:
        if taken is not None:
            taken.close()
    assert done.returncode == 1
    assert "error: no free port" in done.stderr


@pytest.mark.row("constraints", 6)
def test_ctrl_c_closes_the_server(fresh: Workspace) -> None:
    """Block api server: idle, it prints "server closed", no trace."""
    server: ServerProcess = ServerProcess(fresh, free_port())
    done: Finished = server.close()
    shown: str = done.stdout + done.stderr
    assert "server closed" in shown
    assert "Traceback" not in shown


@pytest.mark.row("constraints", 6)
def test_the_makefile_starts_the_server_with_a_port() -> None:
    """Constraints 6: a rule of its own, with --port, outside the CLI."""
    recipes: List[str] = [
        line for line in (ROOT / "Makefile").read_text().splitlines()
        if line.startswith("\t") and "src.api.server" in line]
    assert recipes and all("--port" in line for line in recipes)


@pytest.mark.row("constraints", 6)
def test_the_cli_knows_nothing_of_the_api() -> None:
    """Spec point 4.7: the server has its own entry point."""
    names: List[str] = imported_names(src_trees()["src/__main__.py"])
    assert [name for name in names
            if re.match(r"(src\.api|fastapi|uvicorn)", name)] == []
