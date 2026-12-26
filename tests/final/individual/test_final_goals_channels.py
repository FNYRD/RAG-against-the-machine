"""Goal 9: stdout carries only results; messages go to stderr and the log.

Project names to import (added by the work agent): MinimalAnswer.
"""
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

from final_helpers import (
    CORPUS, LORA_MD, Finished, Workspace, answered, results, source,
    unanswered)
from src.shared.models import MinimalAnswer

def _assert_logged(work: Workspace, command: str, done: Finished) -> None:
    """Check that stderr and the run log hold the same messages.

    Each logged message is taken out of stderr once, wherever it is (it can
    follow the progress bar on its line); then no other one may be left.
    """
    logged: List[str] = [
        f"{event['type']}: {event['message']}"
        for event in work.events(command)
        if event["type"] in ("warning", "error")]
    assert logged
    rest: str = done.stderr
    for shown in sorted(logged, key=len, reverse=True):
        assert shown in rest
        rest = rest.replace(shown, "", 1)
    assert re.findall(r"\b(?:warning|error): .*", rest) == []


@pytest.mark.row("goals", 9)
def test_index_warnings_reach_stderr_and_the_log(fresh: Workspace) -> None:
    """Spec point 4.1 case 4: a file that is not UTF-8 is a warning."""
    bad: Path = fresh.root / CORPUS / "docs/legacy.md"
    bad.write_bytes(b"caf\xe9 adapter\n")
    done: Finished = fresh.index()
    assert done.returncode == 0
    assert "legacy.md" in done.stderr
    _assert_logged(fresh, "index", done)


@pytest.mark.row("goals", 9)
def test_index_stdout_is_one_line(fresh: Workspace) -> None:
    """Block cli: stdout of index is only its final message."""
    done: Finished = fresh.index()
    lines: List[str] = done.stdout.splitlines()
    assert len(lines) == 1
    assert re.fullmatch(
        r"Ingestion complete! Indexed \d+ chunks under data/processed/? "
        r"\(version v1_2000: \d+ files reprocessed, 0 copied\)", lines[0])


@pytest.mark.row("goals", 9)
def test_index_says_on_stderr_that_the_server_will_reload(
        fresh: Workspace) -> None:
    """Spec point 4.1 case 10: with the real name of the version."""
    assert ("if the API server is running, it will load v1_2000 on its "
            "next request") in fresh.index().stderr


@pytest.mark.row("goals", 9)
def test_the_final_message_of_index_is_logged(fresh: Workspace) -> None:
    """Spec point 4: later it is known where each index was saved."""
    done: Finished = fresh.index()
    assert done.stdout.strip() in fresh.messages("index", "final")


@pytest.mark.row("goals", 9)
def test_search_stdout_is_only_the_confirmation(indexed: Workspace) -> None:
    """Spec point 4.2: k above N adds its message only to stderr."""
    done: Finished = indexed.cli("search", "adapter", "--k", "999999",
                                 "--method", "semantic")
    assert re.fullmatch(r"Saved student_search_results to \S+\n",
                        done.stdout)
    assert re.search(r"results (\d+)/\1\b", done.stderr)
    assert re.search(r"results (\d+)/\1\b", indexed.messages("search"))


@pytest.mark.row("goals", 9)
def test_an_error_leaves_stdout_empty(indexed: Workspace) -> None:
    """Goals 9: an error is on stderr and in the log, not on stdout."""
    done: Finished = indexed.cli("search", "adapter", "--k", "-2")
    assert done.stdout == ""
    assert "k must be >= 0" in done.stderr
    _assert_logged(indexed, "search", done)


@pytest.mark.row("goals", 9)
def test_search_dataset_logs_each_skipped_question(
        indexed: Workspace) -> None:
    """Spec point 4.3 cases 2 and 7: with the id of each question."""
    data: Dict[str, Any] = unanswered("adapter", "", "zzqqxx", "adapter")
    data["rag_questions"][3]["question_id"] = "q1"
    done: Finished = indexed.cli(
        "search_dataset", "--dataset_path",
        indexed.write_json("in/lora.json", data), "--k", "1",
        "--save_directory", "out")
    assert done.returncode == 0, done.stderr
    _assert_logged(indexed, "search_dataset", done)
    ids: List[Any] = [event["question_id"]
                      for event in indexed.events("search_dataset")]
    assert {"q1", "q2", "q3"} <= set(ids)


@pytest.mark.row("goals", 9)
def test_search_dataset_stdout_has_only_two_lines(
        indexed: Workspace) -> None:
    """Block cli: the progress bar and the warnings stay on stderr."""
    done: Finished = indexed.cli(
        "search_dataset", "--dataset_path",
        indexed.write_json("in/lora.json", unanswered("adapter", "")),
        "--k", "1", "--save_directory", "out")
    lines: List[str] = done.stdout.splitlines()
    assert lines[0] == "Processed 2 questions"
    assert lines[1].startswith("Saved student_search_results to ")
    assert len(lines) == 2


@pytest.mark.row("goals", 9)
def test_evaluate_stdout_has_only_the_recalls_and_the_report(
        indexed: Workspace) -> None:
    """Spec point 4.6 case 5: the missing recall is told on stderr."""
    good: Dict[str, Any] = source(LORA_MD, 0, 100)
    done: Finished = indexed.cli(
        "evaluate", "--student_search_results_path",
        indexed.write_json("in/found.json", results(
            {"lora": [good], "old": []}, k=5)),
        "--dataset_path",
        indexed.write_json("in/truth.json", answered({"lora": [good]})))
    lines: List[str] = done.stdout.splitlines()
    assert lines[:3] == ["Recall@1: 1.000", "Recall@3: 1.000",
                         "Recall@5: 1.000"]
    assert lines[3].startswith("Report: ") and len(lines) == 4
    assert "recall@10 needs k >= 10 (file has k = 5)" in done.stderr
    _assert_logged(indexed, "evaluate", done)


@pytest.mark.row("goals", 9)
def test_an_error_of_evaluate_is_recorded_once(indexed: Workspace) -> None:
    """Block cli: the error is not written twice on stderr or the log."""
    done: Finished = indexed.cli(
        "evaluate", "--student_search_results_path", "in/none.json",
        "--dataset_path", "in/none.json")
    _assert_logged(indexed, "evaluate", done)
    assert [event["type"] for event in indexed.events("evaluate")] == [
        "error"]


@pytest.mark.row("goals", 9)
def test_answer_stdout_is_one_json_line(
        indexed: Workspace) -> None:
    """Spec point 4.4: the real model, one MinimalAnswer on stdout."""
    done: Finished = indexed.cli("answer", "adapter slots", "--k", "999",
                                 timeout=900)
    assert done.returncode == 0, done.stderr
    assert len(done.stdout.splitlines()) == 1
    MinimalAnswer.model_validate_json(done.stdout)


@pytest.mark.row("goals", 9)
def test_a_locked_log_folder_never_stops_the_command(
        indexed: Workspace) -> None:
    """Block logs: a log that cannot be written only warns on stderr."""
    indexed.logs.mkdir()
    indexed.logs.chmod(0o500)
    try:
        done: Finished = indexed.cli("search", "adapter", "--k", "0")
        failed: Finished = indexed.cli("search", "", "--k", "1")
    finally:
        indexed.logs.chmod(0o700)
    assert done.returncode == 0
    assert "query must not be empty" in failed.stderr


@pytest.mark.row("goals", 9)
def test_a_run_with_nothing_to_say_creates_no_log(
        indexed: Workspace) -> None:
    """Spec point 4: the log folder exists only when it is needed."""
    done: Finished = indexed.cli("search", "adapter", "--k", "1")
    assert done.returncode == 0
    assert not indexed.logs.exists()
