"""Goal 8: the local HTTP API, its status codes and its concurrency.

Project names to import (added by the work agent): AnswerService,
HealthStatus, MinimalAnswer, MinimalSearchResults, RunLog, create_app.
"""
import shutil
import threading
from typing import Any, Dict, Iterator, List

import pytest

from final_helpers import (
    LORA_MD, LORA_TEXT, FakeGenerator, Reply, ServerThread, Workspace)
from src.api.routes import create_app
from src.logs.run_log import RunLog
from src.services.answer_service import AnswerService
from src.shared.models import HealthStatus, MinimalAnswer, MinimalSearchResults

QUERY: str = "adapter slots"
SORRY: str = "something went wrong, sorry"


@pytest.fixture
def no_vectors(indexed: Workspace) -> Workspace:
    """Remove the embeddings; requested before server, it runs first."""
    indexed.vectors_file().unlink()
    return indexed


@pytest.fixture
def server(indexed: Workspace,
           generator: FakeGenerator) -> Iterator[ServerThread]:
    """Serve the indexed workspace with a double of the model."""
    answer_log: RunLog = RunLog("logs", "server_answer")
    service: AnswerService = AnswerService(
        answer_log, RunLog("logs", "server_search"))
    running: ServerThread = ServerThread(create_app(
        service, RunLog("logs", "server_health"), answer_log,
        "data/processed"))
    yield running
    generator.release.set()
    running.close()


@pytest.mark.row("goals", 8)
def test_search_answers_with_its_model(server: ServerThread) -> None:
    """Spec point 4.7: /search returns a MinimalSearchResults."""
    reply: Reply = server.get("/search", query=QUERY, k=2)
    assert reply.status == 200
    body = MinimalSearchResults.model_validate(reply.body)
    assert (body.question, len(body.retrieved_sources)) == (QUERY, 2)


@pytest.mark.row("goals", 8)
def test_answer_answers_with_its_model(
        server: ServerThread, generator: FakeGenerator) -> None:
    """Spec point 4.7: /answer returns a MinimalAnswer."""
    reply: Reply = server.get("/answer", query=QUERY, k=2)
    assert reply.status == 200
    body = MinimalAnswer.model_validate(reply.body)
    assert body.answer == generator.reply


@pytest.mark.row("goals", 8)
def test_health_answers_with_its_model(server: ServerThread) -> None:
    """Spec point 4.9: a healthy server suggests nothing."""
    reply: Reply = server.get("/health")
    assert reply.status == 200
    HealthStatus.model_validate(reply.body)
    assert reply.body == {"index_loaded": True, "action_suggest": None}


@pytest.mark.row("goals", 8)
@pytest.mark.parametrize("route", ["/search", "/answer"])
@pytest.mark.parametrize("params", [
    {}, {"query": QUERY}, {"k": 5}, {"query": QUERY, "k": "abc"},
    {"query": QUERY, "k": "5.5"}, {"query": QUERY, "k": ""}])
def test_a_missing_or_wrong_type_gives_422(
        server: ServerThread, route: str, params: Dict[str, Any]) -> None:
    """Spec point 4.7: 422 for a missing or mistyped parameter."""
    reply: Reply = server.get(route, **params)
    assert reply.status == 422
    assert isinstance(reply.body["detail"], list)


@pytest.mark.row("goals", 8)
@pytest.mark.parametrize("route", ["/search", "/answer"])
@pytest.mark.parametrize("params, message", [
    ({"query": "", "k": 5}, "query must not be empty"),
    ({"query": " \t\n", "k": 5}, "query must not be empty"),
    ({"query": QUERY, "k": -1}, "k must be >= 0"),
    ({"query": QUERY, "k": 5, "method": "bm25"},
     "method must be lexical, semantic or hybrid"),
    ({"query": QUERY, "k": 5, "method": "Lexical"},
     "method must be lexical, semantic or hybrid"),
    ({"query": "zzqqxx", "k": 5}, "no indexed term matches the query"),
])
def test_a_value_against_the_rules_gives_400(
        server: ServerThread, route: str, params: Dict[str, Any],
        message: str) -> None:
    """Spec point 4.7: 400 with the message of the CLI, as text."""
    reply: Reply = server.get(route, **params)
    assert reply.status == 400
    assert message in reply.body["detail"]


@pytest.mark.row("goals", 8)
def test_search_with_k_0_gives_an_empty_list(server: ServerThread) -> None:
    """Spec point 4.7: k = 0 is 200 on /search."""
    reply: Reply = server.get("/search", query=QUERY, k=0)
    assert (reply.status, reply.body["retrieved_sources"]) == (200, [])


@pytest.mark.row("goals", 8)
def test_answer_with_k_0_gives_400(server: ServerThread) -> None:
    """Spec point 4.7: k = 0 breaks the rule of /answer."""
    reply: Reply = server.get("/answer", query=QUERY, k=0)
    assert reply.status == 400
    assert "k must be >= 1 for answer" in reply.body["detail"]


@pytest.mark.row("goals", 8)
@pytest.mark.parametrize("query", [
    "adapter & slots #1?", "¿adapter en español? ñ", "adapter+slots%20"])
def test_the_question_comes_back_as_it_was_sent(
        server: ServerThread, query: str) -> None:
    """Spec point 4.7: the query travels in the URL without changes."""
    reply: Reply = server.get("/search", query=query, k=1)
    assert (reply.status, reply.body["question"]) == (200, query)


@pytest.mark.row("goals", 8)
@pytest.mark.parametrize("route", ["/search", "/answer"])
def test_without_index_gives_503(
        indexed: Workspace, server: ServerThread, route: str) -> None:
    """Spec point 4.7: 503 "run index first" when there is no index."""
    shutil.rmtree(indexed.processed)
    reply: Reply = server.get(route, query=QUERY, k=2)
    assert reply.status == 503
    assert "run index first" in reply.body["detail"]


@pytest.mark.row("goals", 8)
def test_health_without_index_suggests_to_run_index(
        indexed: Workspace, server: ServerThread) -> None:
    """Spec point 4.7: /health stays 200 and says what to do."""
    shutil.rmtree(indexed.processed)
    reply: Reply = server.get("/health")
    assert (reply.status, reply.body) == (200, {
        "index_loaded": False,
        "action_suggest": "no index found: run index"})


@pytest.mark.row("goals", 8)
@pytest.mark.parametrize("method", ["semantic", "hybrid"])
def test_without_embeddings_a_semantic_method_gives_503(
        no_vectors: Workspace, server: ServerThread, method: str) -> None:
    """Block api server: 503 with the message of the terminal."""
    reply: Reply = server.get("/search", query=QUERY, k=2, method=method)
    assert reply.status == 503
    assert f"method {method} is not available" in reply.body["detail"]


@pytest.mark.row("goals", 8)
def test_search_and_health_answer_while_answer_generates(
        server: ServerThread, generator: FakeGenerator) -> None:
    """Goals 8: a /search sent during an /answer returns before it."""
    generator.release.clear()
    replies: List[Reply] = []

    def ask() -> None:
        """Send the slow request."""
        replies.append(server.get("/answer", query=QUERY, k=2))

    slow: threading.Thread = threading.Thread(target=ask)
    slow.start()
    assert generator.entered.wait(30)
    search: Reply = server.get("/search", timeout=20, query=QUERY, k=2)
    health: Reply = server.get("/health", timeout=20)
    assert replies == []
    generator.release.set()
    slow.join(60)
    assert [search.status, health.status, replies[0].status] == [200] * 3


@pytest.mark.row("goals", 8)
def test_two_answers_are_generated_one_at_a_time(
        server: ServerThread, generator: FakeGenerator) -> None:
    """Spec point 4.7: the second /answer waits its turn, then answers."""
    generator.release.clear()
    replies: List[Reply] = []

    def ask(query: str) -> None:
        """Send one /answer."""
        replies.append(server.get("/answer", query=query, k=2))

    threads: List[threading.Thread] = [
        threading.Thread(target=ask, args=(query,))
        for query in ("adapter slots", "adapter rank")]
    for one in threads:
        one.start()
    assert generator.entered.wait(30)
    threads[0].join(2)
    assert len(generator.prompts) == 1
    generator.release.set()
    for one in threads:
        one.join(60)
    assert [reply.status for reply in replies] == [200, 200]


@pytest.mark.row("goals", 8)
def test_a_model_that_fails_while_writing_gives_500(
        server: ServerThread, generator: FakeGenerator) -> None:
    """Block api server: torch without memory is 500, not a traceback."""
    generator.failure = RuntimeError(
        "DefaultCPUAllocator: can't allocate memory")
    reply: Reply = server.get("/answer", query=QUERY, k=2)
    assert (reply.status, reply.body) == (500, {"detail": SORRY})


@pytest.mark.row("goals", 8)
def test_the_server_keeps_serving_after_a_failure(
        server: ServerThread, generator: FakeGenerator) -> None:
    """Block api server: the lock of /answer is free after an error."""
    generator.failure = MemoryError()
    server.get("/answer", query=QUERY, k=2)
    generator.failure = None
    assert server.get("/answer", query=QUERY, k=2).status == 200


@pytest.mark.row("goals", 8)
def test_answer_without_readable_sources_has_the_fixed_text(
        indexed: Workspace, server: ServerThread) -> None:
    """Block api server: no source can be read, a fixed 200 answer."""
    shutil.rmtree(indexed.raw)
    reply: Reply = server.get("/answer", query=QUERY, k=2)
    assert reply.status == 200
    assert reply.body["answer"] == (
        "the answer does not match any source")
    assert reply.body["retrieved_sources"] == []


@pytest.mark.row("goals", 8)
def test_a_new_version_is_served_on_the_next_request(
        indexed: Workspace, server: ServerThread) -> None:
    """Spec point 4.7: index while the server runs, then ask again."""
    assert server.get("/search", query=QUERY, k=2).status == 200
    indexed.write(LORA_MD, LORA_TEXT + "\nSpeculators hotswap here.\n")
    assert indexed.index().returncode == 0
    reply: Reply = server.get("/search", query="hotswap", k=1)
    assert reply.status == 200
    assert reply.body["retrieved_sources"][0]["file_path"] == LORA_MD
