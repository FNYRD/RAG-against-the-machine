"""Constraints 7 and 8: the embedding model and the generation model.

Project names to import (added by the work agent): AnswerInput,
AnswerService, Embedder, EmbedQuestionInput, LoadVersionInput,
MinimalAnswer, RunLog, SemanticRanking, SemanticRankingInput, StoreKeeper,
VersionData, EMBEDDING_MODEL, GENERATION_MODEL.
"""
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from final_helpers import (
    CORPUS, LORA_MD, FakeGenerator, Finished, Workspace, no_model_env)
from src.indexing.embedder import Embedder
from src.logs.run_log import RunLog
from src.retrieval.semantic_ranking import SemanticRanking
from src.services.answer_service import AnswerService
from src.shared.defaults import EMBEDDING_MODEL, GENERATION_MODEL
from src.shared.models import (
    AnswerInput,
    EmbedQuestionInput,
    LoadVersionInput,
    MinimalAnswer,
    SemanticRankingInput,
    VersionData,
)
from src.store.storekeeper import StoreKeeper

LONG_MD: str = f"{CORPUS}/docs/features/long.md"
QUERY: str = "adapter slots"


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """Load the embedding model once for this file."""
    return Embedder()


def _load() -> VersionData:
    """Read the active version of the current folder."""
    data = StoreKeeper().load_version(
        LoadVersionInput(processed_dir="data/processed")).data
    assert data is not None
    return data


@pytest.mark.row("constraints", 7)
def test_the_version_stores_the_name_of_the_model(
        indexed: Workspace) -> None:
    """Constraints 7: all-MiniLM-L6-v2 in the settings."""
    assert _load().settings.embedding_model == EMBEDDING_MODEL
    assert EMBEDDING_MODEL == "all-MiniLM-L6-v2"


@pytest.mark.row("constraints", 7)
def test_every_chunk_has_its_normalized_vectors(indexed: Workspace) -> None:
    """Constraints 7: at least one float32 row of length 1 per chunk."""
    data: VersionData = _load()
    assert data.vectors is not None
    for path, (_, chunks) in data.chunks.items():
        matrices: Dict[str, Any] = data.vectors[path][1]
        assert set(matrices) == {chunk.id for chunk in chunks}
        for matrix in matrices.values():
            assert matrix.dtype == np.float32
            assert matrix.shape[0] >= 1 and matrix.shape[1] == 384
            np.testing.assert_allclose(
                np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)


@pytest.mark.row("constraints", 7)
@pytest.mark.parametrize("words, windows", [
    (0, 1), (1, 1), (253, 1), (254, 1), (255, 2), (508, 2), (509, 3)])
def test_a_text_is_cut_into_windows_of_254_tokens(
        embedder: Embedder, words: int, windows: int) -> None:
    """Constraints 7: just before and after each limit of the model."""
    question: str = " ".join(["model"] * words)
    shape = embedder.embed_question(
        EmbedQuestionInput(question=question)).vectors.shape
    assert shape == (windows, 384)


@pytest.mark.row("constraints", 7)
def test_the_end_of_a_long_chunk_is_found(fresh: Workspace) -> None:
    """Constraints 7: the text after token 256 is not lost."""
    filler: str = ("the engine reads the weights of the model from disk "
                   "and shares them between the workers ") * 18
    fresh.write(LONG_MD, "# Weights\n\n" + filler.strip()
                + " while penguins eat frozen fish in Antarctica.\n")
    assert fresh.index().returncode == 0
    fresh.wait_vectors()
    found: List[Dict[str, Any]] = fresh.search(
        "Which birds live on the ice?", 1, "semantic")
    assert found[0]["file_path"] == LONG_MD


def _matrix(*rows: List[float]) -> Any:
    """Return a matrix whose rows start with some numbers."""
    matrix: Any = np.zeros((len(rows), 384), dtype=np.float32)
    for place, row in enumerate(rows):
        matrix[place, :len(row)] = row
    return matrix


def _rank(k: int) -> List[str]:
    """Rank three chunks, one of them with two windows."""
    vectors: Dict[str, Any] = {LORA_MD: ("0" * 64, {
        "a": _matrix([0.6, 0.8]), "b": _matrix([0.0, 1.0], [1.0, 0.0]),
        "c": _matrix([0.6, 0.8])})}
    return [name for name, _ in SemanticRanking().rank(
        SemanticRankingInput(query=_matrix([1.0]), vectors=vectors,
                             k=k)).ranking]


@pytest.mark.row("constraints", 7)
@pytest.mark.parametrize("k, expected", [
    (0, []), (1, ["b"]), (2, ["b", "a"]), (99, ["b", "a", "c"])])
def test_a_chunk_is_scored_by_its_best_window(
        k: int, expected: List[str]) -> None:
    """Constraints 7: best window first; a tie goes by chunk id."""
    assert _rank(k) == expected


@pytest.mark.row("constraints", 7)
def test_a_missing_model_still_leaves_the_lexical_index(
        fresh: Workspace, tmp_path: Path) -> None:
    """Spec point 4.1 case 15: index works, the failure is logged."""
    done: Finished = fresh.cli("index", env=no_model_env(tmp_path / "none"))
    assert done.returncode == 0, done.stderr
    _wait_events(fresh, "embed")
    assert "all-MiniLM-L6-v2" in fresh.messages("embed")
    assert not fresh.vectors_file().exists()
    assert len(fresh.search(QUERY, 1)) == 1


def _wait_events(work: Workspace, command: str) -> None:
    """Wait until a background command has written to its log."""
    limit: float = time.monotonic() + 120
    while not work.events(command) and time.monotonic() < limit:
        time.sleep(0.2)


def _answer(k: int = 3) -> MinimalAnswer:
    """Answer one question with a new service."""
    return AnswerService(RunLog("logs", "answer")).answer(AnswerInput(
        k=k, query=QUERY, method="lexical",
        processed_dir="data/processed")).answer


@pytest.mark.row("constraints", 8)
def test_the_default_model_is_qwen3() -> None:
    """Constraints 8: Qwen/Qwen3-0.6B without any option."""
    assert GENERATION_MODEL == "Qwen/Qwen3-0.6B"


@pytest.mark.row("constraints", 8)
def test_answer_without_options_uses_the_real_model(
        indexed: Workspace) -> None:
    """Constraints 8: a valid MinimalAnswer from Qwen3-0.6B."""
    done: Finished = indexed.cli(
        "answer", "What is the default value of --max-loras?", "--k", "2",
        timeout=900)
    assert done.returncode == 0, done.stderr
    answer = MinimalAnswer.model_validate_json(done.stdout)
    assert answer.answer.strip()
    assert "<think>" not in answer.answer


@pytest.mark.row("constraints", 8)
def test_another_generator_fits_behind_the_interface(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Constraints 8: any object with the interface can answer."""
    assert _answer().answer == generator.reply


@pytest.mark.row("constraints", 8)
@pytest.mark.parametrize("tokens, used", [
    (1066, 3), (1067, 2), (1600, 2), (1601, 1), (3200, 1)])
def test_the_prompt_never_passes_3200_tokens(
        indexed: Workspace, generator: FakeGenerator, tokens: int,
        used: int) -> None:
    """Spec point 4.4 case 9: sources in order until the budget."""
    generator.tokens_per_source = tokens
    answer: MinimalAnswer = _answer()
    sources: int = sum(
        indexed.text_of(one.model_dump()) in generator.prompts[0]
        for one in answer.retrieved_sources)
    assert (sources, len(answer.retrieved_sources)) == (used, 3)


@pytest.mark.row("constraints", 8)
def test_the_sources_left_out_are_told(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Spec point 4.4 case 9: "only 2/3 sources were used"."""
    generator.tokens_per_source = 1600
    _answer()
    assert "only 2/3" in indexed.messages("answer", "warning")


@pytest.mark.row("constraints", 8)
def test_a_first_source_too_long_never_calls_the_model(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Block answer service: "only 0/3" and the answer is ""."""
    generator.tokens_per_source = 3201
    assert _answer().answer == ""
    assert generator.prompts == []
    assert "only 0/3" in indexed.messages("answer", "warning")


@pytest.mark.row("constraints", 8)
def test_a_smaller_model_lowers_the_budget(
        indexed: Workspace, generator: FakeGenerator) -> None:
    """Block answer service: the model maximum minus 200 tokens."""
    generator.context_tokens = 2048
    generator.tokens_per_source = 1000
    _answer()
    assert "only 1/3" in indexed.messages("answer", "warning")


@pytest.mark.row("constraints", 8)
def test_a_missing_model_is_a_clear_error(
        indexed: Workspace, tmp_path: Path) -> None:
    """Spec point 4.4 case 4: not downloaded and no connection."""
    done: Finished = indexed.cli("answer", QUERY, "--k", "1",
                                 env=no_model_env(tmp_path / "none"))
    assert done.returncode == 1
    assert "error: " in done.stderr
    assert "Traceback" not in done.stderr
