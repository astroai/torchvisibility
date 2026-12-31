"""The stubs for editors and type checkers have the same names as the module."""

import ast
import pathlib

import torchvisibility as tv
from torchvisibility import _core


def test_the_stubs_name_what_is_there():
    tree = ast.parse(pathlib.Path(tv.__file__).with_name("_core.pyi").read_text())
    stubs = {
        node.name: {part.name for part in node.body if isinstance(part, ast.FunctionDef)}
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert set(stubs) | functions == {name for name in tv.__all__ if name not in ("open", "from_tensors", "functional")}
    for name, wanted in stubs.items():
        found = {part for part in vars(getattr(_core, name)) if not part.startswith("_")}
        assert {part for part in wanted if not part.startswith("_")} == found, name
