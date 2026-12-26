"""Goal 5: --method hybrid works, or gives a clear error with its reason.

Project names to import (added by the work agent): AnswerInput,
AnswerService, HybridRanking, HybridRankingInput, RunLog, SearchInput,
SearchService, StudentSearchResults.
"""
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from final_helpers import (
    LORA_MD, FakeGenerator, Finished, Workspace, no_model_env, unanswered)
from src.logs.run_log import RunLog
from src.retrieval.hybrid_ranking import HybridRanking
from src.services.answer_service import AnswerService
from src.services.search_service import SearchService
from src.shared.models import (
    AnswerInput,
    HybridRankingInput,
    SearchInput,
    StudentSearchResults,
)


def _ids(service: SearchService, method: str, k: int) -> List[str]:
    """Return the chunk ids that one method ranks, best first."""
    found = service.search(SearchInput(
        k=k, query="adapter slots of a batch", method=method,
        processed_dir="data/processed")).sources
    return [f"{one.file_path}:{one.first_character_index}-"
            f"{one.last_character_index}" for one in found]


@pytest.mark.row("goals", 5)
@pytest.mark.parametrize("k", [1, 3, 5])
def test_hybrid_fuses_both_rankings_with_rrf(
        indexed: Workspace, k: int) -> None:
    """Spec point 4: RRF, 1 / (100 + place) over the k first of each."""
    service: SearchService = SearchService(RunLog("logs", "search"))
    scores: Dict[str, float] = {}
    for method in ("lexical", "semantic"):
        for place, name in enumerate(_ids(service, method, k), 1):
            scores[name] = scores.get(name, 0.0) + 1 / (100 + place)
    expected: List[Tuple[float, str]] = sorted(
        (-score, name) for name, score in scores.items())
    assert _ids(service, "hybrid", k) == [
        name for _, name in expected[:k]]


@pytest.mark.row("goals", 5)
def test_search_dataset_hybrid_writes_a_valid_file(
        indexed: Workspace) -> None:
    """Goals 5: the hybrid output is a StudentSearchResults."""
    dataset: str = indexed.write_json("in/lora.json", unanswered(
        "How do I serve an adapter?", "How does the scheduler preempt?"))
    done: Finished = indexed.cli(
        "search_dataset", "--dataset_path", dataset, "--k", "3",
        "--save_directory", "out", "--method", "hybrid")
    saved = StudentSearchResults.model_validate(indexed.saved(done))
    assert saved.method == "hybrid"
    assert [len(one.retrieved_sources) for one in saved.search_results] == [
        3, 3]


def _command(command: str, method: str) -> Tuple[str, ...]:
    """Return the line of a command with a semantic method."""
    if command == "search_dataset":
        return (command, "--dataset_path", "in/lora.json", "--k", "3",
                "--save_directory", "out", "--method", method)
    return (command, "adapter slots", "--k", "3", "--method", method)


@pytest.mark.row("goals", 5)
@pytest.mark.parametrize("method", ["semantic", "hybrid"])
@pytest.mark.parametrize("command", ["search", "search_dataset", "answer"])
def test_without_embeddings_the_method_is_not_available(
        indexed: Workspace, command: str, method: str) -> None:
    """Goals 5: the embeddings removed, a clear error and exit 1."""
    indexed.write_json("in/lora.json", unanswered("adapter slots"))
    indexed.vectors_file().unlink()
    done: Finished = indexed.cli(*_command(command, method))
    assert done.returncode == 1
    assert f"method {method} is not available" in done.stderr
    assert not list((indexed.root / "out").glob("*.json"))


@pytest.mark.row("goals", 5)
def test_damaged_embeddings_give_the_same_error(indexed: Workspace) -> None:
    """Spec point 4: embeddings unreadable, e.g. a truncated file."""
    vectors: Path = indexed.vectors_file()
    vectors.write_bytes(vectors.read_bytes()[:200])
    done: Finished = indexed.cli(*_command("search", "hybrid"))
    assert done.returncode == 1
    assert "method hybrid is not available" in done.stderr


@pytest.mark.row("goals", 5)
def test_a_missing_embedding_model_gives_the_same_error(
        indexed: Workspace, tmp_path: Path) -> None:
    """Spec point 4: the model is not downloaded and no connection."""
    done: Finished = indexed.cli(*_command("search", "hybrid"),
                                 env=no_model_env(tmp_path / "empty"))
    assert done.returncode == 1
    assert "method hybrid is not available" in done.stderr


@pytest.mark.row("goals", 5)
def test_answer_uses_the_hybrid_sources(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Goals 5: answer reads the same hybrid sources as search."""
    query: str = "adapter slots of a batch"
    expected: List[Dict[str, Any]] = indexed.search(query, 3, "hybrid")
    answer = AnswerService(RunLog("logs", "answer")).answer(AnswerInput(
        k=3, query=query, method="hybrid",
        processed_dir="data/processed")).answer
    assert [one.model_dump() for one in answer.retrieved_sources] == expected


@pytest.mark.row("goals", 5)
def test_hybrid_still_ranks_when_no_word_is_in_the_index() -> None:
    """Block hybrid k ranking: one empty list does not empty the fusion."""
    near: Any = np.zeros((1, 384), dtype=np.float32)
    near[0, 0] = 1.0
    ranking: List[Tuple[str, float]] = HybridRanking().rank(
        HybridRankingInput(
            query=["paraphrase"], query_vectors=near, tf={}, idf={},
            lengths={f"{LORA_MD}:0-80": 9}, avgdl=9.0,
            vectors={LORA_MD: ("0" * 64, {f"{LORA_MD}:0-80": near})},
            k=5)).ranking
    assert ranking == [(f"{LORA_MD}:0-80", 1 / 101)]
