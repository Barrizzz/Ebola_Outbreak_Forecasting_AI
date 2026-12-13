"""Enforce the hard rules on core modules by inspecting their source."""

import ast
from pathlib import Path

import pytest

CORE_MODULES = sorted((Path(__file__).resolve().parents[1] / "outbreak").rglob("*.py"))
BANNED_IMPORTS = {"matplotlib", "streamlit", "seaborn", "plotly"}


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _module_name(path):
    return path.as_posix().split("/outbreak/")[-1]


@pytest.mark.parametrize("path", CORE_MODULES, ids=_module_name)
def test_no_display_code(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Import):
            assert (
                not {alias.name.split(".")[0] for alias in node.names} & BANNED_IMPORTS
            )
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in BANNED_IMPORTS
        elif isinstance(node, ast.Name):
            assert node.id not in {"print", "st"}


@pytest.mark.parametrize("path", CORE_MODULES, ids=_module_name)
def test_importing_only_defines_things(path):
    _docstring, *body = _tree(path).body or [None]
    allowed = (
        ast.Import,
        ast.ImportFrom,
        ast.FunctionDef,
        ast.ClassDef,
        ast.Assign,
        ast.AnnAssign,
    )
    assert all(isinstance(statement, allowed) for statement in body)


@pytest.mark.parametrize("path", CORE_MODULES, ids=_module_name)
def test_no_global_random_state(path):
    source = path.read_text(encoding="utf-8")
    assert "np.random.seed" not in source
    assert "import random" not in source
