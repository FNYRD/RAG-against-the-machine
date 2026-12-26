"""Order, automatic close and shared fixtures of the final tests."""
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Set, Tuple

import pytest

FINAL: Path = Path(__file__).resolve().parent
sys.path.insert(0, str(FINAL))

from final_helpers import (  # noqa: E402
    ROOT, FakeGenerator, Finished, Workspace, copy_workspace)

DB: str = ("/Users/jesusrosales/Documents/RAG-against-the-machine-/"
           "project.db")
TABLES: Tuple[str, ...] = (
    "goals", "constraints", "prohibitions", "descriptions")
Row = Tuple[str, int]
results: Dict[str, List[Tuple[str, List[Row], str]]] = {
    "individual": [], "scenarios": []}
run_state: Dict[str, bool] = {"full": False}


def _phase(nodeid: str) -> str:
    """Return the phase of a test from its id."""
    return "scenarios" if "scenarios/" in nodeid else "individual"


def _is_scenario(item: pytest.Item) -> bool:
    """Tell whether a test belongs to the scenarios phase."""
    return _phase(item.nodeid) == "scenarios"


def pytest_configure(config: pytest.Config) -> None:
    """Register the mark that names the row of a test."""
    config.addinivalue_line(
        "markers", "row(table, id): row of project.db tested by the test")


def pytest_collection_modifyitems(items: List[pytest.Item]) -> None:
    """Put every individual test before the scenarios."""
    items.sort(key=_is_scenario)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Note whether the run holds every test of final/."""
    files: Set[Path] = {item.path for item in session.items}
    expected: Set[Path] = set(FINAL.glob("*/test_*.py"))
    config: pytest.Config = session.config
    run_state["full"] = (
        expected <= files and not config.option.collectonly
        and not config.option.keyword and not config.option.markexpr
        and not any("::" in arg for arg in config.args))


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip the scenarios when an individual test did not pass."""
    if _is_scenario(item) and any(
            outcome != "passed" for _, _, outcome in results["individual"]):
        pytest.skip("the individual phase has failures")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item) -> Iterator[None]:
    """Attach the rows of the test to its report."""
    outcome: Any = yield
    outcome.get_result().rows = [
        tuple(mark.args) for mark in item.iter_markers("row")]


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Keep one result per test."""
    if report.when == "call" or (
            report.when == "setup" and report.outcome != "passed"):
        results[_phase(report.nodeid)].append(
            (report.nodeid, getattr(report, "rows", []), report.outcome))


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Write the results in project.db when the full run ends."""
    if not run_state["full"] or int(exitstatus) not in (0, 1):
        return
    base: sqlite3.Connection = sqlite3.connect(DB)
    base.execute("DELETE FROM test")
    for table in TABLES:
        base.execute(f"UPDATE {table} SET compliance = 'not_yet'")
    for phase in ("individual", "scenarios"):
        for nodeid, rows, outcome in results[phase]:
            base.execute(
                "INSERT INTO test (phase, test, rows, outcome) "
                "VALUES (?, ?, ?, ?)",
                (phase, nodeid,
                 ";".join(f"{table} {row}" for table, row in rows),
                 outcome))
    failed: Set[Row] = {
        row for _, rows, outcome in results["individual"]
        if outcome != "passed" for row in rows}
    tested: Set[Row] = {
        row for _, rows, _ in results["individual"] for row in rows}
    for table, row_id in tested - failed:
        base.execute(f"UPDATE {table} SET compliance = 'partially' "
                     "WHERE id = ?", (row_id,))
    scenarios = results["scenarios"]
    if scenarios and not failed and all(
            outcome == "passed" for _, _, outcome in scenarios):
        for table in TABLES:
            base.execute(f"UPDATE {table} SET compliance = 'complied' "
                         "WHERE compliance = 'partially'")
    base.commit()
    base.close()


@pytest.fixture(scope="session")
def template(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """Return the small corpus, indexed at 2000 with its embeddings."""
    work: Workspace = Workspace(tmp_path_factory.mktemp("template") / "rag")
    work.write_corpus()
    done: Finished = work.index()
    assert done.returncode == 0, done.stderr
    work.wait_vectors()
    return work


@pytest.fixture
def indexed(template: Workspace, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> Iterator[Workspace]:
    """Return a private copy of the indexed workspace, as current folder."""
    work: Workspace = copy_workspace(template, tmp_path / "rag")
    monkeypatch.chdir(work.root)
    yield work
    work.stop_background()


@pytest.fixture
def fresh(tmp_path: Path,
          monkeypatch: pytest.MonkeyPatch) -> Iterator[Workspace]:
    """Return a workspace with the small corpus and no index."""
    work: Workspace = Workspace(tmp_path / "rag")
    work.write_corpus()
    monkeypatch.chdir(work.root)
    yield work
    work.stop_background()


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch) -> FakeGenerator:
    """Replace the generation model by a double without weights."""
    fake: FakeGenerator = FakeGenerator()

    def load() -> FakeGenerator:
        """Count each load of the model."""
        fake.loads += 1
        return fake

    monkeypatch.setattr("src.services.generator.QwenGenerator", load)
    monkeypatch.setattr("src.services.answer_service.QwenGenerator", load,
                        raising=False)
    return fake


def _full_workspace(root: Path) -> Workspace:
    """Return a workspace that reads the real vLLM corpus by link."""
    work: Workspace = Workspace(root)
    assert (ROOT / "data/raw/vllm-0.10.1").is_dir(), "corpus missing"
    work.raw.parent.mkdir(parents=True)
    work.raw.symlink_to(ROOT / "data/raw")
    return work


@pytest.fixture(scope="session")
def full(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Workspace]:
    """Index the whole vLLM corpus once (lexical only) and time it."""
    work: Workspace = _full_workspace(tmp_path_factory.mktemp("full") / "rag")
    start: float = time.monotonic()
    done: Finished = work.index(timeout=900)
    work.elapsed = time.monotonic() - start
    work.message = done.stdout
    assert done.returncode == 0, done.stderr
    work.had_vectors = work.vectors_file().is_file()
    work.stop_background()
    yield work
    work.stop_background()
    shutil.rmtree(work.root, ignore_errors=True)


@pytest.fixture(scope="session")
def full_vectors(full: Workspace, tmp_path_factory: pytest.TempPathFactory
                 ) -> Iterator[Workspace]:
    """Return the whole corpus with embeddings.

    The active version of data/processed is copied when it has its vectors
    (it is only read); otherwise they are computed here, which is long.
    """
    store: Path = ROOT / "data/processed"
    pointer: Path = store / "ACTIVE"
    name: str = pointer.read_text().strip() if pointer.is_file() else ""
    if not name or not (store / name / "vectors.npy").is_file():
        assert full.index(timeout=900).returncode == 0
        full.wait_vectors(4 * 3600)
        yield full
        return
    work: Workspace = _full_workspace(
        tmp_path_factory.mktemp("vectors") / "rag")
    shutil.copytree(store / name, work.processed / name)
    shutil.copy(pointer, work.processed / "ACTIVE")
    yield work
    shutil.rmtree(work.root, ignore_errors=True)
