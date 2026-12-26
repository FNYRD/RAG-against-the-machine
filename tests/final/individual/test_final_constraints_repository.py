"""Constraints 1, 2, 3, 14, 15, 16, 17 and 18: the repository itself.

Project names to import (added by the work agent): none.
"""
import ast
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Set

import pytest

from final_helpers import (
    ROOT, Finished, Workspace, child_env, plain_strings, src_trees)

RULES: List[str] = ["install", "run", "debug", "clean", "lint"]
SECTIONS: List[str] = [
    "Description", "Instructions", "Resources", "System architecture",
    "Chunking strategy", "Retrieval method", "Performance analysis",
    "Design decisions", "Challenges faced", "Example usage"]


def _run(command: List[str], cwd: Path = ROOT,
         timeout: float = 900) -> "subprocess.CompletedProcess[str]":
    """Run a tool as the evaluator does, outside any active venv."""
    env: Dict[str, str] = child_env()
    env.pop("VIRTUAL_ENV", None)
    return subprocess.run(command, cwd=cwd, env=env, timeout=timeout,
                          capture_output=True, text=True,
                          stdin=subprocess.DEVNULL)


@pytest.mark.row("constraints", 1)
@pytest.mark.parametrize("name", ["pyproject.toml", "uv.lock"])
def test_uv_files_are_at_the_root(name: str) -> None:
    """Constraints 1: both files of uv are at the repository root."""
    assert (ROOT / name).is_file()


@pytest.mark.row("constraints", 1)
def test_the_lock_matches_the_project() -> None:
    """Constraints 1: uv sync would not need to resolve again."""
    done = _run(["uv", "lock", "--check"])
    assert done.returncode == 0, done.stderr


@pytest.mark.row("constraints", 1)
def test_a_clean_clone_works_after_uv_sync(tmp_path: Path) -> None:
    """Constraints 1: git clone, uv sync, put the data, run index."""
    clone: Path = tmp_path / "rag"
    cloned = _run(["git", "clone", "--quiet", str(ROOT), str(clone)])
    assert cloned.returncode == 0, cloned.stderr
    synced = _run(["uv", "sync"], clone, 1800)
    assert synced.returncode == 0, synced.stderr
    work: Workspace = Workspace(clone)
    work.write_corpus()
    done = _run(["uv", "run", "python", "-m", "src", "index"], clone)
    work.stop_background()
    assert done.returncode == 0, done.stderr


@pytest.mark.row("constraints", 2)
def test_python_3_10_is_the_oldest_accepted() -> None:
    """Constraints 2: pyproject.toml declares Python 3.10 or later."""
    text: str = (ROOT / "pyproject.toml").read_text()
    found = re.search(r'requires-python\s*=\s*">=\s*3\.(\d+)', text)
    assert found is not None and int(found.group(1)) >= 10


@pytest.mark.row("constraints", 2)
def test_make_lint_passes() -> None:
    """Constraints 2: flake8 and mypy on the whole repository."""
    done = _run(["make", "lint"])
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.row("constraints", 2)
@pytest.mark.parametrize("flag", [
    "--warn-return-any", "--warn-unused-ignores",
    "--ignore-missing-imports", "--disallow-untyped-defs",
    "--check-untyped-defs"])
def test_lint_uses_the_flags_of_the_subject(flag: str) -> None:
    """Spec point 5: the lint rule runs mypy with every flag."""
    assert flag in _run(["make", "-n", "lint"]).stdout


@pytest.mark.row("constraints", 2)
def test_every_parameter_and_return_is_typed() -> None:
    """Constraints 2: type hints on parameters and returns of src/."""
    missing: List[str] = []
    for path, tree in src_trees().items():
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            given: List[ast.arg] = (node.args.posonlyargs + node.args.args
                                    + node.args.kwonlyargs)
            bare: List[str] = [
                one.arg for one in given
                if one.annotation is None and one.arg not in ("self", "cls")]
            if bare or node.returns is None:
                missing.append(f"{path}:{node.lineno} {node.name} {bare}")
    assert missing == []


@pytest.mark.row("constraints", 2)
def test_every_public_piece_has_a_docstring() -> None:
    """Constraints 2: PEP 257 docstrings, bonus files included."""
    missing: List[str] = []
    for path, tree in src_trees().items():
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
                public: bool = not node.name.startswith("_")
                if public and not ast.get_docstring(node):
                    missing.append(f"{path}:{node.lineno} {node.name}")
    assert missing == []


@pytest.mark.row("constraints", 3)
@pytest.mark.parametrize("rule", RULES)
def test_the_makefile_has_the_rule(rule: str) -> None:
    """Constraints 3: the evaluator calls each rule by its name."""
    done = _run(["make", "-n", rule])
    assert done.returncode == 0, done.stderr


@pytest.mark.row("constraints", 3)
def test_debug_uses_pdb() -> None:
    """Constraints 3: the debug rule starts pdb."""
    assert "pdb" in _run(["make", "-n", "debug"]).stdout


@pytest.mark.row("constraints", 3)
def test_clean_removes_caches_and_keeps_the_data(tmp_path: Path) -> None:
    """Constraints 3: clean, run on a copy with caches and a corpus."""
    shutil.copy(ROOT / "Makefile", tmp_path / "Makefile")
    caches: List[Path] = [
        tmp_path / "src/__pycache__", tmp_path / "src/api/__pycache__",
        tmp_path / ".mypy_cache"]
    for cache in caches:
        cache.mkdir(parents=True)
        (cache / "old.pyc").write_bytes(b"\x00")
    corpus: Path = tmp_path / "data/raw/vllm-0.10.1/README.md"
    corpus.parent.mkdir(parents=True)
    corpus.write_text("# vLLM\n")
    done = _run(["make", "clean"], tmp_path)
    assert done.returncode == 0, done.stderr
    assert [cache for cache in caches if cache.exists()] == []
    assert corpus.is_file()


@pytest.mark.row("constraints", 3)
def test_clean_works_twice(tmp_path: Path) -> None:
    """Constraints 3: with nothing to remove it still ends well."""
    shutil.copy(ROOT / "Makefile", tmp_path / "Makefile")
    assert _run(["make", "clean"], tmp_path).returncode == 0
    assert _run(["make", "clean"], tmp_path).returncode == 0


@pytest.mark.row("constraints", 14)
@pytest.mark.parametrize("path", [
    "src/__main__.py", "pyproject.toml", "uv.lock", "README.md",
    "Makefile"])
def test_the_layout_of_the_subject_is_there(path: str) -> None:
    """Constraints 14: the evaluator looks for these files."""
    assert (ROOT / path).is_file()


@pytest.mark.row("constraints", 14)
def test_index_uses_the_default_folders(fresh: Workspace) -> None:
    """Constraints 14: index alone reads data/raw, writes the index."""
    assert fresh.cli("index").returncode == 0
    assert (fresh.processed / "ACTIVE").is_file()


@pytest.mark.row("constraints", 14)
def test_search_uses_the_default_output_folder(indexed: Workspace) -> None:
    """Spec point 4.2: data/output/search_results/search/ by default."""
    indexed.search("adapter", 1)
    folder: Path = indexed.root / "data/output/search_results/search"
    names: List[str] = [path.name for path in folder.iterdir()]
    assert len(names) == 1
    assert re.fullmatch(
        r"search_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d\.json", names[0])


@pytest.mark.row("constraints", 15)
def test_the_first_line_of_the_readme_is_the_one_of_the_subject() -> None:
    """Constraints 15: in italics, with a real login."""
    first: str = (ROOT / "README.md").read_text().splitlines()[0]
    assert re.fullmatch(
        r"([*_])This project has been created as part of the 42 "
        r"curriculum by [a-z][\w-]*(, [a-z][\w-]*)*\.?\1", first.strip())


@pytest.mark.row("constraints", 15)
@pytest.mark.parametrize("section", SECTIONS)
def test_the_readme_has_the_section(section: str) -> None:
    """Constraints 15: the ten sections are titles of the README."""
    text: str = (ROOT / "README.md").read_text()
    assert re.search(rf"^#+ .*{section}", text, re.M | re.I)


@pytest.mark.row("constraints", 15)
def test_no_section_of_the_readme_is_empty() -> None:
    """Constraints 15: a title without text explains nothing."""
    text: str = re.sub(r"```.*?```", "code",
                       (ROOT / "README.md").read_text(), flags=re.S)
    parts: List[str] = re.split(r"^## ", text, flags=re.M)[1:]
    empty: List[str] = [part.splitlines()[0] for part in parts
                        if not "".join(part.splitlines()[1:]).strip()]
    assert empty == []


@pytest.mark.row("constraints", 16)
def test_every_file_is_opened_inside_with() -> None:
    """Constraints 16: no open() of src/ outside a with block."""
    loose: List[str] = []
    for path, tree in src_trees().items():
        managed: Set[int] = {
            id(item.context_expr) for node in ast.walk(tree)
            if isinstance(node, (ast.With, ast.AsyncWith))
            for item in node.items}
        loose += [f"{path}:{node.lineno}" for node in ast.walk(tree)
                  if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name)
                  and node.func.id == "open" and id(node) not in managed]
    assert loose == []


@pytest.mark.row("constraints", 16)
def test_no_error_is_silenced_without_a_type() -> None:
    """Constraints 16: a bare except would also hide a Ctrl+C."""
    bare: List[str] = [
        f"{path}:{node.lineno}" for path, tree in src_trees().items()
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler) and node.type is None]
    assert bare == []


@pytest.mark.row("constraints", 16)
def test_search_leaves_no_file_open(indexed: Workspace) -> None:
    """Constraints 16: Python itself reports each unclosed file."""
    done: Finished = indexed.cli("search", "adapter", "--k", "2", env={
        "PYTHONWARNINGS": "always::ResourceWarning"})
    leaked: List[str] = [
        line for line in done.stderr.splitlines()
        if "ResourceWarning" in line and "data/" in line]
    assert done.returncode == 0
    assert leaked == []


@pytest.mark.row("constraints", 17)
def test_the_tests_of_the_project_pass() -> None:
    """Constraints 17: uv run pytest ends well (final/ is this run)."""
    done = _run(["uv", "run", "pytest", "-q", "-p", "no:cacheprovider",
                 "--ignore=tests/final"], timeout=7200)
    assert done.returncode == 0, done.stdout[-3000:]


@pytest.mark.row("constraints", 18)
def test_the_code_never_asks_for_a_gpu() -> None:
    """Constraints 18: no cuda or mps device in src/."""
    asked: List[str] = [
        f"{path}: {text}" for path, tree in src_trees().items()
        for text in plain_strings(tree)
        if re.search(r"\b(cuda|mps)\b", text)]
    assert asked == []


@pytest.mark.row("constraints", 18)
def test_the_bonuses_run_without_a_gpu(fresh: Workspace) -> None:
    """Constraints 18: index and hybrid with CUDA_VISIBLE_DEVICES ""."""
    assert child_env()["CUDA_VISIBLE_DEVICES"] == ""
    assert fresh.index().returncode == 0
    fresh.wait_vectors()
    assert len(fresh.search("adapter", 2, "hybrid")) == 2
