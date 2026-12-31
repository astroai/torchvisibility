"""Where the tests find real observations, and how they make tables of their own."""

import os
import pathlib
import tomllib

import pytest

# Several devices of JAX on one processor stand for GPUs. JAX looks at this when it begins.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = pathlib.Path(os.environ.get("TORCHVISIBILITY_DATA", "~/.cache/torchvisibility")).expanduser()


def corpus():
    """The names of all public observations that casacore reads, whether they are here or not."""
    with open(ROOT / "corpus.toml", "rb") as file:
        entries = tomllib.load(file)["file"]
    return [entry["name"] for entry in entries if entry["kind"] not in ("raw", "uvfits")] + ["rasg"]


@pytest.fixture
def observation(request):
    """The path of a real observation. `python tools/corpus.py` fetches them."""
    path = DATA / request.param
    if not path.exists():
        pytest.skip(f"{path} is not here")
    return path
