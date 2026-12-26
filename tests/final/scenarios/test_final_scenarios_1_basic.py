"""Basic scenarios: one user, one corpus, the commands in their order.

Project names to import (added by the work agent): MinimalAnswer,
StudentSearchResultsAndAnswer.
"""
from typing import Any, Dict, List

import pytest

from final_helpers import (
    CONFIG_PY, LORA_MD, LORA_TEXT, Finished, Workspace, answered, recall,
    source, unanswered)
from src.shared.models import MinimalAnswer, StudentSearchResultsAndAnswer


@pytest.mark.row("descriptions", 1)
@pytest.mark.row("constraints", 4)
@pytest.mark.row("goals", 4)
def test_first_question_of_a_new_user(fresh: Workspace) -> None:
    """Spec points 4.1 and 4.4: index, then ask one question."""
    assert fresh.index().returncode == 0
    done: Finished = fresh.cli(
        "answer", "What is the default value of the flag --max-loras?",
        "--k", "3", timeout=900)
    assert done.returncode == 0, done.stderr
    answer = MinimalAnswer.model_validate_json(done.stdout)
    assert LORA_MD in {one.file_path for one in answer.retrieved_sources}
    assert "1" in answer.answer or "one" in answer.answer.lower()
    assert "<think>" not in answer.answer


@pytest.mark.row("constraints", 5)
@pytest.mark.row("constraints", 14)
@pytest.mark.row("goals", 1)
@pytest.mark.row("prohibitions", 2)
def test_the_defense_pipeline_on_the_small_corpus(fresh: Workspace) -> None:
    """Spec point 4.11: index, search_dataset, evaluate, answer_dataset."""
    end: int = len(LORA_TEXT)
    truth: Dict[str, Any] = answered({
        "slots": [source(LORA_MD, 0, end)],
        "rank": [source(CONFIG_PY, 0, 500)]})
    texts: List[str] = ["How many adapter slots can a batch hold?",
                        "Where is verify_lora_rank defined?"]
    for one, text in zip(truth["rag_questions"], texts):
        one["question"] = text
    fresh.write_json("data/datasets/AnsweredQuestions/lora.json", truth)
    asked: Dict[str, Any] = {"rag_questions": [
        {"question_id": one["question_id"], "question": one["question"]}
        for one in truth["rag_questions"]]}
    dataset: str = fresh.write_json(
        "data/datasets/UnansweredQuestions/lora.json", asked)
    assert fresh.index().returncode == 0
    searched: Finished = fresh.cli(
        "search_dataset", "--dataset_path", dataset, "--k", "10",
        "--save_directory",
        "data/output/search_results/UnansweredQuestions")
    found: Dict[str, Any] = fresh.saved(searched)
    path: str = "data/output/search_results/UnansweredQuestions/lora.json"
    measured: Finished = fresh.cli(
        "evaluate", "--student_search_results_path", path,
        "--dataset_path", "data/datasets/AnsweredQuestions/lora.json")
    for n in (1, 3, 5, 10):
        assert f"Recall@{n}: {recall(found, truth, n):.3f}" in (
            measured.stdout)
    written: Finished = fresh.cli(
        "answer_dataset", "--student_search_results_path", path,
        "--save_directory",
        "data/output/search_results_and_answer/UnansweredQuestions",
        timeout=1200)
    final = StudentSearchResultsAndAnswer.model_validate(
        fresh.saved(written))
    assert [one.question_id for one in final.search_results] == [
        "slots", "rank"]
    assert all(one.answer for one in final.search_results)


@pytest.mark.row("goals", 9)
@pytest.mark.row("goals", 4)
@pytest.mark.row("prohibitions", 5)
def test_a_dataset_full_of_odd_questions(indexed: Workspace) -> None:
    """Spec points 4.3 and 4.5: a dataset edited by an evaluator."""
    data: Dict[str, Any] = unanswered(
        "", "zzqqxx", "adapter slots", "🚀", "the", "adapter " * 800)
    data["rag_questions"].append(dict(data["rag_questions"][2]))
    done: Finished = indexed.cli(
        "search_dataset", "--dataset_path",
        indexed.write_json("in/odd.json", data), "--k", "1",
        "--save_directory", "found")
    assert done.returncode == 0, done.stderr
    written: Finished = indexed.cli(
        "answer_dataset", "--student_search_results_path",
        "found/odd.json", "--save_directory", "out", timeout=1200)
    assert written.returncode == 0, written.stderr
    answers: Dict[str, str] = {
        one["question_id"]: one["answer"]
        for one in indexed.saved(written)["search_results"]}
    assert list(answers) == ["q1", "q2", "q3", "q4", "q5", "q6"]
    assert [name for name, text in answers.items() if not text][:4] == [
        "q1", "q2", "q4", "q5"]
    assert "logs/answer_dataset_" in written.stderr


@pytest.mark.row("goals", 7)
@pytest.mark.row("goals", 5)
@pytest.mark.row("constraints", 8)
def test_the_same_question_twice_with_the_real_model(
        indexed: Workspace) -> None:
    """Goals 7: the second run hits the search and the answer cache.

    Each hit writes its own event, so the second run writes it twice.
    """
    hit: str = "served from cache: v1_2000"
    line: List[str] = ["answer", "How many adapter slots by default?",
                       "--k", "2", "--method", "hybrid"]
    first: Finished = indexed.cli(*line, timeout=900)
    assert first.returncode == 0, first.stderr
    assert indexed.messages("answer", "info").count(hit) == 0
    second: Finished = indexed.cli(*line, timeout=900)
    assert second.returncode == 0, second.stderr
    assert indexed.messages("answer", "info").count(hit) == 2
    one = MinimalAnswer.model_validate_json(first.stdout)
    two = MinimalAnswer.model_validate_json(second.stdout)
    assert (one.answer, one.retrieved_sources) == (
        two.answer, two.retrieved_sources)
