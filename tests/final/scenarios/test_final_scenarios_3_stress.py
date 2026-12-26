"""Stress scenarios: the whole vLLM corpus, up to the limits of the spec.

Project names to import (added by the work agent): StudentSearchResults,
StudentSearchResultsAndAnswer.
"""
import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List

import pytest

from final_helpers import (
    CORPUS, ROOT, Finished, Reply, ServerProcess, Workspace, free_port,
    public_dataset, recall)
from src.shared.models import (
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


def _questions(topic: str) -> List[Dict[str, Any]]:
    """Return the public questions of a topic."""
    data: Dict[str, Any] = json.loads(
        public_dataset("UnansweredQuestions", topic).read_text())
    found: List[Dict[str, Any]] = data["rag_questions"]
    return found


@pytest.fixture
def server(full_vectors: Workspace) -> Iterator[ServerProcess]:
    """Start the real server on the whole corpus."""
    running: ServerProcess = ServerProcess(full_vectors, free_port())
    yield running
    running.kill()


@pytest.fixture
def editable(full: Workspace, tmp_path: Path) -> Iterator[Workspace]:
    """Return the whole corpus copied, with the index already built."""
    work: Workspace = Workspace(tmp_path / "rag")
    shutil.copytree(ROOT / CORPUS, work.root / CORPUS, symlinks=True)
    name: str = full.active()
    shutil.copytree(full.processed / name, work.processed / name)
    shutil.copy(full.processed / "ACTIVE", work.processed / "ACTIVE")
    yield work
    work.stop_background()
    shutil.rmtree(work.root, ignore_errors=True)


@pytest.mark.row("goals", 1)
@pytest.mark.row("constraints", 5)
@pytest.mark.row("prohibitions", 2)
@pytest.mark.parametrize("topic", ["docs", "code"])
def test_every_source_of_a_public_dataset_is_real(
        full: Workspace, topic: str) -> None:
    """Spec points 4.3 and 4.6: valid ranges, own recall confirmed."""
    done: Finished = full.cli(
        "search_dataset", "--dataset_path",
        str(public_dataset("UnansweredQuestions", topic)), "--k", "10",
        "--save_directory", f"data/output/scenario/{topic}", timeout=600)
    found: Dict[str, Any] = full.saved(done)
    StudentSearchResults.model_validate(found)
    for one in found["search_results"]:
        for cited in one["retrieved_sources"]:
            text: str = full.text_of(cited)
            assert text.strip()
            assert len(text) == (cited["last_character_index"]
                                 - cited["first_character_index"]) <= 2000
    truth: Path = public_dataset("AnsweredQuestions", topic)
    path: str = done.stdout.strip().splitlines()[-1].split(" to ", 1)[1]
    measured: Finished = full.cli(
        "evaluate", "--student_search_results_path", path,
        "--dataset_path", str(truth))
    expected: float = recall(found, json.loads(truth.read_text()), 5)
    assert f"Recall@5: {expected:.3f}" in measured.stdout


@pytest.mark.row("goals", 6)
@pytest.mark.row("goals", 2)
@pytest.mark.row("constraints", 11)
@pytest.mark.row("goals", 9)
def test_one_new_file_in_the_whole_corpus(editable: Workspace) -> None:
    """Goals 6: only the new file is chunked, within the 5 minutes."""
    page: str = f"{CORPUS}/docs/features/quokkaloader.md"
    editable.write(page, "# Loader\n\nThe quokkaloader reads shards.\n")
    start: float = time.monotonic()
    done: Finished = editable.index(timeout=900)
    elapsed: float = time.monotonic() - start
    editable.stop_background()
    assert done.returncode == 0, done.stderr
    assert "version v2_2000: 1 files reprocessed" in done.stdout
    assert elapsed <= 300
    assert editable.search("quokkaloader", 1)[0]["file_path"] == page


@pytest.mark.row("goals", 3)
@pytest.mark.row("goals", 5)
@pytest.mark.row("prohibitions", 2)
def test_hybrid_fills_every_question_of_the_docs(
        full_vectors: Workspace) -> None:
    """Goals 3 and 5: ten valid sources per question, within 90 s."""
    start: float = time.monotonic()
    done: Finished = full_vectors.cli(
        "search_dataset", "--dataset_path",
        str(public_dataset("UnansweredQuestions", "docs")), "--k", "10",
        "--save_directory", "data/output/hybrid", "--method", "hybrid",
        timeout=600)
    elapsed: float = time.monotonic() - start
    for one in full_vectors.saved(done)["search_results"]:
        widths: List[int] = [
            cited["last_character_index"] - cited["first_character_index"]
            for cited in one["retrieved_sources"]]
        assert len(widths) == 10
        assert 0 < min(widths) and max(widths) <= 2000
    assert elapsed <= 90


@pytest.mark.row("goals", 4)
@pytest.mark.row("constraints", 8)
@pytest.mark.row("constraints", 18)
@pytest.mark.row("goals", 9)
def test_real_answers_of_the_public_questions(full: Workspace) -> None:
    """Spec point 4.11 step 4: ten real questions, k = 10, on CPU."""
    chosen: List[Dict[str, Any]] = (
        _questions("docs")[:5] + _questions("code")[:5])
    dataset: str = full.write_json(
        "data/ten_public.json", {"rag_questions": chosen})
    searched: Finished = full.cli(
        "search_dataset", "--dataset_path", dataset, "--k", "10",
        "--save_directory", "data/output/ten", timeout=600)
    assert searched.returncode == 0, searched.stderr
    written: Finished = full.cli(
        "answer_dataset", "--student_search_results_path",
        "data/output/ten/ten_public.json", "--save_directory",
        "data/output/ten_answers", timeout=3600)
    assert written.returncode == 0, written.stderr
    assert "Processed 10 questions, 0 without answer" in written.stdout
    final = StudentSearchResultsAndAnswer.model_validate(
        full.saved(written))
    assert [one.question_id for one in final.search_results] == [
        one["question_id"] for one in chosen]
    for one in final.search_results:
        assert one.answer.strip()
        assert "<think>" not in one.answer


@pytest.mark.row("goals", 8)
@pytest.mark.row("goals", 5)
@pytest.mark.row("constraints", 13)
def test_two_clients_send_200_questions_during_an_answer(
        server: ServerProcess) -> None:
    """Spec point 4.7: 2 clients at once, 200 hybrid searches, 1 answer."""
    texts: List[str] = [
        one["question"] for one in _questions("docs") + _questions("code")]
    texts = (texts * 200)[:200]
    replies: Dict[int, Reply] = {}
    answers: List[Reply] = []

    def answer() -> None:
        """Ask for one real answer."""
        answers.append(server.get(
            "/answer", timeout=1800, query=texts[0], k=10))

    def search(first: int) -> None:
        """Send half of the questions, one after another."""
        for place in range(first, 200, 2):
            replies[place] = server.get(
                "/search", query=texts[place], k=10, method="hybrid")

    threads: List[threading.Thread] = [
        threading.Thread(target=answer),
        threading.Thread(target=search, args=(0,)),
        threading.Thread(target=search, args=(1,))]
    for one in threads:
        one.start()
    for one in threads:
        one.join(1800)
    assert len(replies) == 200
    assert {reply.status for reply in replies.values()} == {200}
    assert all(replies[place].body["question"] == text
               for place, text in enumerate(texts))
    assert [reply.status for reply in answers] == [200]
