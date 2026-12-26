"""Goals 1, 2 and 3: recall@5, indexing time and retrieval throughput.

Project names to import (added by the work agent): EvaluateInput,
EvaluateOutput, EvaluationService, RunLog, SearchInput, SearchService.
"""
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from final_helpers import (
    LORA_MD, Finished, Workspace, answered, public_dataset, recall, results,
    source)
from src.logs.run_log import RunLog
from src.services.evaluation_service import EvaluationService
from src.services.search_service import SearchService
from src.shared.models import EvaluateInput, EvaluateOutput, SearchInput

GOOD: Dict[str, Any] = source(LORA_MD, 0, 100)
FAR: Dict[str, Any] = source(LORA_MD, 300, 400)


def _search_public(full: Workspace, topic: str) -> Dict[str, Any]:
    """Search the public dataset of a topic as the defense does."""
    done: Finished = full.cli(
        "search_dataset", "--dataset_path",
        str(public_dataset("UnansweredQuestions", topic)), "--k", "10",
        "--save_directory", f"data/output/search_results/{topic}",
        timeout=600)
    assert done.returncode == 0, done.stderr
    return full.saved(done)


def _evaluate(work: Workspace, found: Dict[str, Any],
              dataset: Dict[str, Any]) -> EvaluateOutput:
    """Evaluate a results file against a dataset, both given as data."""
    data: EvaluateInput = EvaluateInput(
        student_search_results_path=work.write_json("in/found.json", found),
        dataset_path=work.write_json("in/lora_public.json", dataset),
        report_dir="reports")
    return EvaluationService(RunLog("logs", "evaluate")).evaluate(data)


@pytest.mark.row("goals", 1)
@pytest.mark.parametrize("topic, minimum", [("docs", 0.80), ("code", 0.50)])
def test_recall_at_5_reaches_the_goal(
        full: Workspace, topic: str, minimum: float) -> None:
    """Goals 1: recall@5 >= 80 % on docs and >= 50 % on code.

    Recall is computed here with the definition of spec point 3.
    """
    truth: Dict[str, Any] = json.loads(
        public_dataset("AnsweredQuestions", topic).read_text())
    reached: float = recall(_search_public(full, topic), truth, 5)
    assert reached >= minimum


@pytest.mark.row("goals", 1)
@pytest.mark.parametrize("first, expected", [(95, 0.0), (94, 1.0)])
def test_iou_limit_is_strict(
        fresh: Workspace, first: int, expected: float) -> None:
    """Spec point 3: IoU of exactly 0.05 is a miss, 0.06 is a hit."""
    report: EvaluateOutput = _evaluate(
        fresh, results({"lora": [source(LORA_MD, first, 100)]}),
        answered({"lora": [GOOD]}))
    assert report.recalls[1] == expected


@pytest.mark.row("goals", 1)
def test_a_wide_chunk_around_a_tiny_source_is_a_miss(
        fresh: Workspace) -> None:
    """Spec point 3: a 2000 wide result over 100 characters is IoU 0.05."""
    report: EvaluateOutput = _evaluate(
        fresh, results({"lora": [source(LORA_MD, 0, 2000)]}),
        answered({"lora": [GOOD]}))
    assert report.recalls[1] == 0.0


@pytest.mark.row("goals", 1)
def test_a_hit_in_place_6_counts_only_from_recall_at_10(
        fresh: Workspace) -> None:
    """Spec point 3: only the first k results count for recall@k."""
    report: EvaluateOutput = _evaluate(
        fresh, results({"lora": [FAR] * 5 + [GOOD]}),
        answered({"lora": [GOOD]}))
    assert report.recalls == {1: 0.0, 3: 0.0, 5: 0.0, 10: 1.0}


@pytest.mark.row("goals", 1)
def test_a_hit_in_place_5_counts_for_recall_at_5(fresh: Workspace) -> None:
    """Spec point 3: the last place inside the top 5 still counts."""
    report: EvaluateOutput = _evaluate(
        fresh, results({"lora": [FAR] * 4 + [GOOD]}),
        answered({"lora": [GOOD]}))
    assert report.recalls == {1: 0.0, 3: 0.0, 5: 1.0, 10: 1.0}


@pytest.mark.row("goals", 1)
def test_recall_is_the_share_of_correct_sources(fresh: Workspace) -> None:
    """Spec point 3: one of two correct sources found gives 0.5."""
    report: EvaluateOutput = _evaluate(
        fresh, results({"lora": [GOOD, GOOD]}),
        answered({"lora": [GOOD, FAR]}))
    assert report.recalls[10] == 0.5


@pytest.mark.row("goals", 1)
def test_file_path_is_compared_verbatim(fresh: Workspace) -> None:
    """Spec point 3: the same file written with ./ in front is a miss."""
    report: EvaluateOutput = _evaluate(
        fresh, results({"lora": [source(f"./{LORA_MD}", 0, 100)]}),
        answered({"lora": [GOOD]}))
    assert report.recalls[10] == 0.0


@pytest.mark.row("goals", 1)
def test_an_unanswered_question_counts_as_zero(fresh: Workspace) -> None:
    """Spec point 4.6 case 3 b: a question not in the results is a 0."""
    report: EvaluateOutput = _evaluate(
        fresh, results({"lora": [GOOD]}),
        answered({"lora": [GOOD], "awq": [GOOD]}))
    assert report.recalls[1] == 0.5


@pytest.mark.row("goals", 1)
def test_a_question_without_sources_leaves_the_average(
        fresh: Workspace) -> None:
    """Spec point 4.6 case 4: a 0/0 question does not lower the mean."""
    report: EvaluateOutput = _evaluate(
        fresh, results({"lora": [GOOD], "awq": []}),
        answered({"lora": [GOOD], "awq": []}))
    assert report.recalls[1] == 1.0


@pytest.mark.row("goals", 2)
def test_full_lexical_index_takes_at_most_5_minutes(
        full: Workspace) -> None:
    """Goals 2: index of the whole vLLM corpus ends within 300 s."""
    assert full.elapsed <= 300


@pytest.mark.row("goals", 2)
def test_full_index_does_not_wait_for_the_embeddings(
        full: Workspace) -> None:
    """Spec point 4.1 case 17: the final message comes before them."""
    assert full.message.startswith("Ingestion complete!")
    assert not full.had_vectors


def _two_hundred_questions(folder: Path) -> str:
    """Write the largest dataset of goal 3 from the public questions."""
    questions: List[str] = []
    for topic in ("docs", "code"):
        data: Dict[str, Any] = json.loads(
            public_dataset("UnansweredQuestions", topic).read_text())
        questions += [one["question"] for one in data["rag_questions"]]
    repeated: List[str] = (questions * 200)[:200]
    target: Path = folder / "dataset_200_public.json"
    target.write_text(json.dumps({"rag_questions": [
        {"question_id": f"q{place}", "question": text}
        for place, text in enumerate(repeated)]}))
    return str(target)


@pytest.mark.row("goals", 3)
@pytest.mark.parametrize("method", ["lexical", "hybrid"])
def test_200_questions_take_at_most_90_seconds(
        full_vectors: Workspace, tmp_path: Path, method: str) -> None:
    """Goals 3: search_dataset on 200 questions, whole corpus, <= 90 s."""
    dataset: str = _two_hundred_questions(tmp_path)
    start: float = time.monotonic()
    done: Finished = full_vectors.cli(
        "search_dataset", "--dataset_path", dataset, "--k", "10",
        "--save_directory", str(tmp_path / "out"), "--method", method,
        timeout=600)
    elapsed: float = time.monotonic() - start
    assert done.returncode == 0, done.stderr
    assert elapsed <= 90


@pytest.mark.row("goals", 3)
def test_a_loaded_index_answers_in_milliseconds(
        full_vectors: Workspace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spec point 3, goal 3: a loaded index is queried in < 1 second."""
    monkeypatch.chdir(full_vectors.root)
    service: SearchService = SearchService(RunLog("logs", "search"))
    times: List[float] = []
    for number in range(12):
        data: SearchInput = SearchInput(
            k=10, query=f"scheduler preemption of request {number}",
            method="lexical", processed_dir="data/processed")
        start: float = time.monotonic()
        service.search(data)
        times.append(time.monotonic() - start)
    assert statistics.median(times[1:]) < 1.0
