"""Where the tests find real observations, and how they make tables of their own."""

import os
import pathlib
import tomllib

import pytest

DATA = pathlib.Path(os.environ.get("TORCHVISIBILITY_DATA", "~/.cache/torchvisibility")).expanduser()


def corpus():
    """The names of all public observations, whether they are here or not."""
    with open(pathlib.Path(__file__).parent.parent / "corpus.toml", "rb") as file:
        return [entry["name"] for entry in tomllib.load(file)["file"]] + ["rasg"]


@pytest.fixture
def observation(request):
    """The path of a real observation. `python tools/corpus.py` fetches them."""
    path = DATA / request.param
    if not path.exists():
        pytest.skip(f"{path} is not here")
    return path
