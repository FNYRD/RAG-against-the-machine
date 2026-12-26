"""Goal 4: answers grounded in their sources, without think blocks.

Project names to import (added by the work agent): AnswerDatasetInput,
AnswerDatasetOutput, AnswerInput, AnswerService, MinimalAnswer, RunLog.
"""
import hashlib
import json
from typing import Any, Dict, List

import pytest

from final_helpers import (
    LORA_MD, LORA_TEXT, QUANT_TEXT, FakeGenerator, Workspace, results,
    source)
from src.logs.run_log import RunLog
from src.services.answer_service import AnswerService
from src.shared.models import (
    AnswerDatasetInput,
    AnswerDatasetOutput,
    AnswerInput,
    MinimalAnswer,
)

QUANT_MD: str = LORA_MD.replace("lora.md", "quantization.md")


def _answer(k: int = 3) -> MinimalAnswer:
    """Answer one question about the adapter support."""
    service: AnswerService = AnswerService(RunLog("logs", "answer"))
    return service.answer(AnswerInput(
        k=k, query="How many adapter slots?", method="lexical",
        processed_dir="data/processed")).answer


def _answer_file(work: Workspace,
                 found: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run answer_dataset over a results file and read its answers."""
    path: str = work.write_json("in/found.json", found)
    service: AnswerService = AnswerService(RunLog("logs", "answer_dataset"))
    done: AnswerDatasetOutput = service.answer_dataset(AnswerDatasetInput(
        student_search_results_path=path, save_directory="out"))
    answers: List[Dict[str, Any]] = json.loads(
        (work.root / done.path).read_text())["search_results"]
    return answers


def _hashes(work: Workspace, *paths: str) -> Dict[str, str]:
    """Return the current SHA-256 of some corpus files."""
    return {path: hashlib.sha256(
        (work.root / path).read_bytes()).hexdigest() for path in paths}


@pytest.mark.row("goals", 4)
@pytest.mark.parametrize("reply", [
    "<think>\n\n</think>\n\nThe default is 1.",
    "<think>max-loras?\nIt says 1.</think>The default is 1.",
    "<think>a</think>The default is 1.<think>b\nc</think>",
])
def test_think_blocks_never_reach_the_answer(
        indexed: Workspace, generator: FakeGenerator, reply: str) -> None:
    """Spec point 4.4 case 5: any think block of Qwen3 is removed."""
    generator.reply = reply
    assert _answer().answer.strip() == "The default is 1."


@pytest.mark.row("goals", 4)
def test_a_think_block_cut_by_the_token_limit_is_not_shown(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Goals 4 and ANSWER_TOKENS = 200: the cut can lose </think>."""
    generator.reply = "<think>\nThe sources talk about max-loras and"
    assert "<think>" not in _answer().answer


@pytest.mark.row("goals", 4)
def test_an_answer_with_only_a_think_block_is_empty(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.4 case 6: nothing left gives "" with its sources."""
    generator.reply = "<think>\nI do not know.\n</think>\n\n"
    answer: MinimalAnswer = _answer()
    assert answer.answer == ""
    assert len(answer.retrieved_sources) == 3


@pytest.mark.row("goals", 4)
def test_the_prompt_holds_the_exact_text_of_every_source(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Goals 4: the model reads the corpus text of the cited ranges."""
    answer: MinimalAnswer = _answer()
    for cited in answer.retrieved_sources:
        assert indexed.text_of(cited.model_dump()) in generator.prompts[0]


@pytest.mark.row("goals", 4)
def test_the_prompt_holds_the_question(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Block answer service: the prompt ends with the question."""
    _answer()
    assert "How many adapter slots?" in generator.prompts[0]


@pytest.mark.row("goals", 4)
def test_a_question_without_sources_never_calls_the_model(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.5 case 7: retrieved_sources [] gives answer ""."""
    answers: List[Dict[str, Any]] = _answer_file(
        indexed, results({"skipped": []}))
    assert answers[0]["answer"] == ""
    assert generator.prompts == []


@pytest.mark.row("goals", 4)
@pytest.mark.parametrize("first, last", [
    (0, 0), (50, 10), (0, len(LORA_TEXT) + 1), (-5, 20), (0, 2001)])
def test_a_bad_range_never_calls_the_model(
        indexed: Workspace, generator: FakeGenerator, first: int,
        last: int) -> None:
    """Spec point 4.5 case 8 a: empty, inverted, outside or too wide."""
    answers: List[Dict[str, Any]] = _answer_file(indexed, results(
        {"lora": [source(LORA_MD, first, last)]},
        file_hashes=_hashes(indexed, LORA_MD)))
    assert answers[0]["answer"] == ""
    assert generator.prompts == []


@pytest.mark.row("goals", 4)
def test_a_range_that_ends_at_the_last_character_is_used(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.5 case 8 a: the end of the file is still inside."""
    last: int = len(LORA_TEXT)
    _answer_file(indexed, results(
        {"lora": [source(LORA_MD, last - 21, last)]},
        file_hashes=_hashes(indexed, LORA_MD)))
    assert LORA_TEXT[-21:].strip() in generator.prompts[0]


@pytest.mark.row("goals", 4)
def test_a_file_changed_since_the_search_is_left_out(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.5 case 8 b: only the unchanged source is read."""
    hashes: Dict[str, str] = _hashes(indexed, LORA_MD, QUANT_MD)
    indexed.write(LORA_MD, "x" + LORA_TEXT)
    _answer_file(indexed, results(
        {"lora": [source(LORA_MD, 0, 80), source(QUANT_MD, 0, 80)]},
        file_hashes=hashes))
    assert QUANT_TEXT[:80] in generator.prompts[0]
    assert LORA_TEXT[1:80] not in generator.prompts[0]


@pytest.mark.row("goals", 4)
def test_a_source_without_its_hash_is_left_out(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.5 case 8 c: a results file of another tool."""
    answers: List[Dict[str, Any]] = _answer_file(
        indexed, results({"lora": [source(LORA_MD, 0, 80)]}))
    assert answers[0]["retrieved_sources"] == [source(LORA_MD, 0, 80)]
    assert answers[0]["answer"] == ""


@pytest.mark.row("goals", 4)
def test_a_deleted_file_does_not_stop_the_other_questions(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.5 case 8 a: a cited file no longer in the corpus."""
    hashes: Dict[str, str] = _hashes(indexed, LORA_MD, QUANT_MD)
    (indexed.root / LORA_MD).unlink()
    answers: List[Dict[str, Any]] = _answer_file(indexed, results(
        {"lora": [source(LORA_MD, 0, 80)],
         "awq": [source(QUANT_MD, 0, 80)]}, file_hashes=hashes))
    assert [one["answer"] for one in answers] == ["", generator.reply]
