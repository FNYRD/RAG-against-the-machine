"""Lifecycle scenarios: the corpus, the index and the server change.

Project names to import (added by the work agent): none.
"""
import signal
import threading
import time
from typing import Any, Dict, Iterator, List

import pytest

from final_helpers import (
    CORPUS, LORA_MD, LORA_TEXT, SCHEDULER_PY, SCHEDULER_TEXT, Finished,
    Reply, ServerProcess, Started, Workspace, free_port, unanswered)

QUERY: str = "adapter slots"


@pytest.fixture
def server(fresh: Workspace) -> Iterator[ServerProcess]:
    """Start the real server on a corpus that has no index yet."""
    running: ServerProcess = ServerProcess(fresh, free_port())
    yield running
    running.kill()


@pytest.mark.row("goals", 6)
@pytest.mark.row("constraints", 11)
@pytest.mark.row("constraints", 13)
def test_a_day_of_changes_in_the_corpus(fresh: Workspace) -> None:
    """Spec point 4.1 cases 12, 13 and 16, one after another."""
    assert fresh.index(1000).returncode == 0
    assert "version v1_2000" in fresh.index(2000).stdout
    fresh.search(QUERY, 1)
    again: Finished = fresh.index(1000)
    assert again.returncode == 0 and fresh.active() == "v1_1000"
    fresh.write(LORA_MD, LORA_TEXT + "\nSpeculators hotswap here.\n")
    changed: Finished = fresh.index(1000)
    assert "version v2_1000: 1 files reprocessed" in changed.stdout
    assert fresh.search("hotswap", 1)[0]["file_path"] == LORA_MD
    (fresh.root / LORA_MD).unlink()
    assert "0 files reprocessed" in fresh.index(1000).stdout
    gone: Finished = fresh.cli("search", "hotswap", "--k", "1")
    assert "no indexed term matches the query" in gone.stderr
    fresh.stop_background()
    kept: List[str] = [one.name for one in fresh.processed.glob("v*")]
    assert kept == ["v3_1000"]


@pytest.mark.row("goals", 5)
@pytest.mark.row("goals", 6)
@pytest.mark.row("constraints", 7)
def test_hybrid_follows_the_background_embeddings(fresh: Workspace) -> None:
    """Spec point 4.1 case 17: not available, available, and again."""
    fresh.index()
    fresh.stop_background()
    line: List[str] = ["search", QUERY, "--k", "3", "--method", "hybrid"]
    early: Finished = fresh.cli(*line)
    assert early.returncode == 1
    assert "method hybrid is not available" in early.stderr
    fresh.index()
    fresh.wait_vectors()
    assert fresh.cli(*line).returncode == 0
    fresh.write(LORA_MD, "Moved.\n" + LORA_TEXT)
    fresh.index()
    fresh.wait_vectors()
    for cited in fresh.search(QUERY, 3, "hybrid"):
        assert fresh.text_of(cited).strip()
    assert fresh.active() == "v2_2000"


@pytest.mark.row("goals", 4)
@pytest.mark.row("goals", 6)
@pytest.mark.row("goals", 9)
def test_results_that_got_old_before_answering(indexed: Workspace) -> None:
    """Spec point 4.5 case 8: warn, then index and search again."""
    dataset: str = indexed.write_json(
        "in/lora.json", unanswered("Where is preempt_by_recompute?"))
    search: List[str] = ["search_dataset", "--dataset_path", dataset,
                         "--k", "1", "--save_directory", "found"]
    answer: List[str] = [
        "answer_dataset", "--student_search_results_path",
        "found/lora.json", "--save_directory", "out"]
    assert indexed.cli(*search).returncode == 0
    indexed.write(SCHEDULER_PY, "# New header\n" + SCHEDULER_TEXT)
    old: Finished = indexed.cli(*answer, timeout=900)
    assert old.returncode == 0, old.stderr
    assert indexed.saved(old)["search_results"][0]["answer"] == ""
    assert "scheduler.py" in old.stderr
    assert indexed.index().returncode == 0
    assert indexed.cli(*search).returncode == 0
    new: Finished = indexed.cli(*answer, timeout=900)
    assert indexed.saved(new)["search_results"][0]["answer"] != ""


@pytest.mark.row("goals", 8)
@pytest.mark.row("constraints", 6)
@pytest.mark.row("constraints", 12)
def test_a_server_started_before_the_first_index(
        fresh: Workspace, server: ServerProcess) -> None:
    """Spec point 4.7: 503, then index, then the same as the CLI."""
    assert server.get("/search", query=QUERY, k=2).status == 503
    assert server.get("/health").body["index_loaded"] is False
    assert fresh.index().returncode == 0
    fresh.wait_vectors()
    for method in ("lexical", "semantic", "hybrid"):
        reply: Reply = server.get("/search", query=QUERY, k=2,
                                  method=method)
        assert reply.status == 200
        assert reply.body["retrieved_sources"] == fresh.search(
            QUERY, 2, method)
    assert server.get("/health").body == {
        "index_loaded": True, "action_suggest": None}
    done: Finished = server.close()
    assert "server closed" in done.stdout + done.stderr
    assert "Traceback" not in done.stderr


@pytest.mark.row("goals", 8)
@pytest.mark.row("goals", 5)
@pytest.mark.row("constraints", 11)
def test_the_server_sees_the_embeddings_arrive(
        fresh: Workspace, server: ServerProcess) -> None:
    """Block storekeeper: a loaded version receives its vectors later."""
    fresh.index()
    fresh.stop_background()
    assert server.get("/search", query=QUERY, k=2).status == 200
    assert server.get("/search", query=QUERY, k=2,
                      method="semantic").status == 503
    fresh.index()
    fresh.wait_vectors()
    assert server.get("/search", query=QUERY, k=2,
                      method="semantic").status == 200


@pytest.mark.row("goals", 8)
@pytest.mark.row("constraints", 11)
@pytest.mark.row("prohibitions", 5)
def test_a_corrupt_new_version_while_the_server_runs(
        fresh: Workspace, server: ServerProcess) -> None:
    """Spec point 4.7: serve the old one, tell it, recover with index."""
    fresh.index()
    old: Reply = server.get("/search", query=QUERY, k=2)
    assert old.status == 200
    fresh.write(f"{CORPUS}/docs/new.md", "Speculators hotswap here.\n")
    fresh.index()
    fresh.stop_background()
    (fresh.processed / "v2_2000/chunks.json").write_bytes(b'{"half')
    for _ in range(3):
        served: Reply = server.get("/search", query="adapter rank", k=1)
        assert served.status == 200
    health: Dict[str, Any] = server.get("/health").body
    assert health["index_loaded"] is True
    assert "index version v2_2000 cannot be loaded" in (
        health["action_suggest"])
    assert "still serving the previous version" in health["action_suggest"]
    repaired: Finished = fresh.index()
    assert repaired.returncode == 0, repaired.stderr
    fixed: Reply = server.get("/search", query="hotswap", k=1)
    assert fixed.status == 200
    assert server.get("/health").body["action_suggest"] is None


@pytest.mark.row("constraints", 11)
@pytest.mark.row("prohibitions", 5)
@pytest.mark.row("goals", 6)
def test_index_killed_again_and_again(indexed: Workspace) -> None:
    """Spec point 4.1 cases 7 and 9: five deaths, then a good run."""
    indexed.write_many_modules(120)
    for delay in (1.0, 1.5, 2.0, 3.0, 4.0):
        started: Started = indexed.start("index")
        time.sleep(delay)
        if started.process.poll() is None:
            started.process.send_signal(signal.SIGKILL)
        started.finish()
        assert indexed.search(QUERY, 1)
    done: Finished = indexed.index()
    assert done.returncode == 0, done.stderr
    indexed.stop_background()
    assert not (indexed.processed / "v_writing").exists()
    assert "/vllm/worker/" in indexed.search(
        "shard of the worker", 1)[0]["file_path"]


@pytest.mark.row("goals", 4)
@pytest.mark.row("goals", 8)
@pytest.mark.row("constraints", 18)
def test_ctrl_c_on_the_server_lets_the_answer_finish(
        fresh: Workspace, server: ServerProcess) -> None:
    """Block api server: the real answer in progress is delivered."""
    fresh.index()
    replies: List[Reply] = []

    def ask() -> None:
        """Send one real /answer."""
        replies.append(server.get("/answer", timeout=900, query=QUERY, k=3))

    asking: threading.Thread = threading.Thread(target=ask)
    asking.start()
    time.sleep(3)
    server.started.interrupt()
    asking.join(900)
    done: Finished = server.started.finish(900)
    assert replies and replies[0].status == 200
    assert "server closed" in done.stdout + done.stderr
    assert "Traceback" not in done.stderr
