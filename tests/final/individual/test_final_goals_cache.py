"""Goal 7: repeated queries come from the disk cache, which never breaks.

Project names to import (added by the work agent): AnswerInput,
AnswerService, MinimalAnswer, RunLog.
"""
from pathlib import Path
from typing import Any, Dict, List

import pytest

from final_helpers import (
    LORA_MD, LORA_TEXT, FakeGenerator, Finished, Workspace)
from src.logs.run_log import RunLog
from src.services.answer_service import AnswerService
from src.shared.models import AnswerInput, MinimalAnswer

HIT: str = "served from cache: v1_2000"
QUERY: str = "adapter slots"


def _answer(k: int = 2, query: str = QUERY) -> MinimalAnswer:
    """Answer with a new service, as each CLI command does."""
    return AnswerService(RunLog("logs", "answer")).answer(AnswerInput(
        k=k, query=query, method="lexical",
        processed_dir="data/processed")).answer


def _entries(work: Workspace) -> List[Path]:
    """Return every file of the cache."""
    return [path for path in (work.processed / "cache").rglob("*")
            if path.is_file()]


@pytest.mark.row("goals", 7)
def test_a_repeated_search_is_served_from_the_cache(
        indexed: Workspace) -> None:
    """Goals 7: same query, k and method, same sources and a log event."""
    first: List[Dict[str, Any]] = indexed.search(QUERY, 2)
    assert HIT not in indexed.messages("search")
    assert indexed.search(QUERY, 2) == first
    assert HIT in indexed.messages("search", "info")


@pytest.mark.row("goals", 7)
def test_a_repeated_answer_does_not_call_the_model(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Goals 7: the second answer comes from the cache."""
    first: MinimalAnswer = _answer()
    second: MinimalAnswer = _answer()
    assert second.answer == first.answer
    assert len(generator.prompts) == 1


@pytest.mark.row("goals", 7)
def test_a_cached_answer_does_not_load_the_model(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Block answer service: a hit answers without loading the model."""
    _answer()
    _answer()
    assert generator.loads == 1


@pytest.mark.row("goals", 7)
def test_a_cached_answer_has_a_new_question_id(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Block answer service: question_id is a new uuid each time."""
    assert _answer().question_id != _answer().question_id


@pytest.mark.row("goals", 7)
def test_another_k_is_not_served_with_the_old_sources(
        indexed: Workspace) -> None:
    """Goals 7: k is part of the key."""
    assert len(indexed.search(QUERY, 2)) == 2
    assert len(indexed.search(QUERY, 1)) == 1


@pytest.mark.row("goals", 7)
def test_another_method_is_computed_again(indexed: Workspace) -> None:
    """Goals 7: the method is part of the key."""
    indexed.search(QUERY, 2)
    indexed.search(QUERY, 2, "semantic")
    assert HIT not in indexed.messages("search")


@pytest.mark.row("goals", 7)
def test_an_empty_answer_is_not_stored(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Block answer service: only a non-empty answer is stored."""
    generator.reply = ""
    _answer()
    generator.reply = "The default is 1."
    assert _answer().answer == "The default is 1."


@pytest.mark.row("goals", 7)
@pytest.mark.parametrize("content", [
    b"", b"{", b"null", b"\xff\xfe\x00", b'[{"file_path": 5}]',
    b'{"answer": 5}'])
def test_a_corrupt_entry_is_computed_again(
        indexed: Workspace, content: bytes) -> None:
    """Spec point 4.8 case 1: ignored, with a warning in the log."""
    expected: List[Dict[str, Any]] = indexed.search(QUERY, 2)
    entries: List[Path] = _entries(indexed)
    assert entries
    for path in entries:
        path.write_bytes(content)
    assert indexed.search(QUERY, 2) == expected
    assert indexed.messages("search", "warning")


@pytest.mark.row("goals", 7)
def test_a_corrupt_answer_entry_is_generated_again(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.8 case 1: the same for a stored answer."""
    _answer()
    for path in _entries(indexed):
        path.write_bytes(b'{"answer": ')
    assert _answer().answer == generator.reply
    assert len(generator.prompts) == 2


@pytest.mark.row("goals", 7)
def test_a_locked_cache_folder_never_breaks_the_answer(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.8 case 2: answered with a warning, not stored."""
    folder: Path = indexed.processed / "cache"
    folder.mkdir()
    folder.chmod(0o500)
    try:
        assert _answer().answer == generator.reply
    finally:
        folder.chmod(0o700)
    assert indexed.messages("answer", "warning")
    assert _entries(indexed) == []


@pytest.mark.row("goals", 7)
def test_a_locked_cache_folder_never_breaks_search(
        indexed: Workspace) -> None:
    """Spec point 4.8 case 2: search still writes its file."""
    folder: Path = indexed.processed / "cache"
    folder.mkdir()
    folder.chmod(0o500)
    try:
        found: List[Dict[str, Any]] = indexed.search(QUERY, 2)
    finally:
        folder.chmod(0o700)
    assert len(found) == 2


@pytest.mark.row("goals", 7)
def test_no_temporary_entry_is_left(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.8 case 3: only complete .json entries stay."""
    for number in range(5):
        _answer(query=f"adapter slots {number}")
    assert {path.suffix for path in _entries(indexed)} == {".json"}


@pytest.mark.row("goals", 7)
def test_a_new_index_never_serves_the_old_sources(
        indexed: Workspace) -> None:
    """Spec point 4.8: the entries of an old version are not used."""
    indexed.search("max loras", 1)
    indexed.write(LORA_MD, "Moved to another page.\n" + LORA_TEXT)
    done: Finished = indexed.index()
    assert done.returncode == 0, done.stderr
    for cited in indexed.search("max loras", 1):
        assert "loras" in indexed.text_of(cited)
    assert "served from cache" not in indexed.messages("search")
