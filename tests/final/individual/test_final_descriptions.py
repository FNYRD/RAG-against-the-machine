"""Descriptions 1 to 4: the product as a whole and its two users.

Project names to import (added by the work agent): AnswerInput,
AnswerService, RunLog.
"""
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

from final_helpers import (
    COMMANDS, CORPUS, LORA_MD, ROOT, SCHEDULER_PY, FakeGenerator, Finished,
    ServerProcess, Workspace, free_port, source, unanswered)
from src.logs.run_log import RunLog
from src.services.answer_service import AnswerService
from src.shared.models import AnswerInput


# Description 1: four stages, from the CLI or from the API.

@pytest.mark.row("descriptions", 1)
@pytest.mark.parametrize("question, path", [
    ("How many adapter slots can a batch hold?", LORA_MD),
    ("Where is preempt_by_recompute defined?", SCHEDULER_PY),
    ("numba datasets", f"{CORPUS}/requirements/cpu.txt")])
def test_the_evidence_of_each_file_type_reaches_the_model(
        indexed: Workspace, generator: FakeGenerator, question: str,
        path: str) -> None:
    """Spec point 1: index, retrieve, augment and generate."""
    answer = AnswerService(RunLog("logs", "answer")).answer(AnswerInput(
        k=1, query=question, method="lexical",
        processed_dir="data/processed")).answer
    cited: Dict[str, Any] = answer.retrieved_sources[0].model_dump()
    assert cited["file_path"] == path
    assert indexed.text_of(cited) in generator.prompts[0]


@pytest.mark.row("descriptions", 1)
@pytest.mark.parametrize("method", ["lexical", "semantic", "hybrid"])
def test_the_api_returns_the_same_results_as_the_cli(
        indexed: Workspace, method: str) -> None:
    """Descriptions 1: same sources in the same order."""
    query: str = "How is an adapter chosen?"
    expected: List[Dict[str, Any]] = indexed.search(query, 3, method)
    server: ServerProcess = ServerProcess(indexed, free_port())
    try:
        body: Any = server.get("/search", query=query, k=3,
                               method=method).body
    finally:
        server.kill()
    assert body["retrieved_sources"] == expected


@pytest.mark.row("descriptions", 1)
def test_only_code_and_documentation_are_cited(indexed: Workspace) -> None:
    """Descriptions 1: .py, .md and .txt, never the binary file."""
    done: Finished = indexed.cli("search", "adapter", "--k", "999",
                                 "--method", "semantic")
    paths: List[str] = [
        one["file_path"] for one in
        indexed.saved(done)["search_results"][0]["retrieved_sources"]]
    assert {Path(path).suffix for path in paths} == {".py", ".md", ".txt"}


# Description 2: the five bonuses plug in, the mandatory part stands.

@pytest.mark.row("descriptions", 2)
def test_the_mandatory_part_works_without_any_bonus(
        indexed: Workspace) -> None:
    """Descriptions 2: no vectors, no cache; lexical is the same."""
    expected: List[Dict[str, Any]] = indexed.search("adapter slots", 3)
    indexed.vectors_file().unlink()
    cache: Path = indexed.processed / "cache"
    for path in cache.rglob("*.json"):
        path.unlink()
    cache.chmod(0o500)
    try:
        found: List[Dict[str, Any]] = indexed.search("adapter slots", 3)
    finally:
        cache.chmod(0o700)
    assert found == expected


@pytest.mark.row("descriptions", 2)
def test_lexical_is_the_default_method(indexed: Workspace) -> None:
    """Spec point 4: hybrid only with --method hybrid."""
    dataset: str = indexed.write_json("in/lora.json", unanswered("adapter"))
    done: Finished = indexed.cli(
        "search_dataset", "--dataset_path", dataset, "--k", "1",
        "--save_directory", "out")
    assert indexed.saved(done)["method"] == "lexical"


@pytest.mark.row("descriptions", 2)
def test_a_paraphrase_is_found_by_the_semantic_bonus(
        indexed: Workspace) -> None:
    """Descriptions 2: a match by meaning, not by the exact words.

    "model" is the indexed word that spec point 4.2 case 3 asks for; it is
    in several pages, so it does not point to the expected one.
    """
    found: List[Dict[str, Any]] = indexed.search(
        "reduce the RAM usage of a model with lower numerical accuracy", 1,
        "semantic")
    assert found[0]["file_path"].endswith("quantization.md")


# Description 3: evaluators that push it with odd inputs.

ODD: List[str] = [
    "What is LoRA?", "¿Qué es un adapter?", "🚀 adapter 🚀",
    "adapter' OR '1'='1", "../../etc/passwd adapter", "adapter\nslots",
    "ADAPTER", "max_lora_rank", "`enable_lora=True`", "$(whoami) adapter",
    "adapter " * 1500, "asdkjh adapter", "vllm serve <model>",
    "max-loras=1", "50% adapter {} %s"]


@pytest.mark.row("descriptions", 3)
@pytest.mark.parametrize("query", ODD)
def test_an_odd_question_is_searched_normally(
        indexed: Workspace, query: str) -> None:
    """Spec point 4.2: one known word is enough to search."""
    done: Finished = indexed.cli("search", query, "--k", "1")
    assert done.returncode == 0, done.stderr
    saved: Dict[str, Any] = indexed.saved(done)["search_results"][0]
    assert saved["question"] == query
    assert len(saved["retrieved_sources"]) == 1


@pytest.mark.row("descriptions", 3)
@pytest.mark.parametrize("query", ["?", "...", "the", "is it not", "🚀"])
def test_a_question_without_any_useful_word_is_rejected(
        indexed: Workspace, query: str) -> None:
    """Spec point 4.2 case 3: only signs or stop words."""
    done: Finished = indexed.cli("search", query, "--k", "5")
    assert done.returncode == 1
    assert "no indexed term matches the query" in done.stderr


@pytest.mark.row("descriptions", 3)
def test_a_huge_k_returns_everything_once(indexed: Workspace) -> None:
    """Spec point 4.2 case 6: N sources, none repeated."""
    found: List[Dict[str, Any]] = indexed.search(
        "adapter", 999999, "semantic")
    keys = {json.dumps(one, sort_keys=True) for one in found}
    assert len(keys) == len(found) > 3


@pytest.mark.row("descriptions", 3)
def test_file_paths_have_the_form_that_the_moulinette_compares(
        indexed: Workspace) -> None:
    """Spec point 4.10: data/raw/vllm-0.10.1/..., never ./ or absolute."""
    for cited in indexed.search("adapter", 3):
        assert re.match(r"data/raw/vllm-0\.10\.1/", cited["file_path"])
        assert set(cited) == set(source("", 0, 0))


# Description 4: recruiters that read the README and the repository.

def _readme() -> str:
    """Return the text of the README."""
    return (ROOT / "README.md").read_text()


@pytest.mark.row("descriptions", 4)
def test_the_readme_gives_the_measured_recall() -> None:
    """Descriptions 4: recall@k figures, not only words."""
    assert re.search(r"recall@\s?5", _readme(), re.I)
    assert re.search(r"\b\d{2}(\.\d+)?\s?%|\b0\.\d{2,}", _readme())


@pytest.mark.row("descriptions", 4)
def test_every_command_of_the_readme_exists() -> None:
    """Descriptions 4: the examples can be copied and run."""
    used: List[str] = re.findall(r"python -m src (\w+)", _readme())
    assert used
    assert set(used) <= set(COMMANDS)


@pytest.mark.row("descriptions", 4)
def test_every_local_link_of_the_readme_exists() -> None:
    """Descriptions 4: no broken link or image."""
    links: List[str] = re.findall(r"\]\(([^)\s]+)\)", _readme())
    broken: List[str] = [
        link for link in links
        if not re.match(r"[a-z]+:|#", link)
        and not (ROOT / link.split("#")[0]).exists()]
    assert broken == []


@pytest.mark.row("descriptions", 4)
def test_the_readme_shows_the_example_usage_as_code() -> None:
    """Descriptions 4: the example usage has at least one command."""
    parts: List[str] = re.split(
        r"^#+ .*Example usage.*$", _readme(), flags=re.M | re.I)
    assert len(parts) >= 2
    assert "```" in parts[-1]
