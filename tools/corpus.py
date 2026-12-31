"""Fetches the public files that the tests and benchmarks read, and checks them.

python tools/corpus.py [NAME...]    all of them, or those whose name contains one of these words
"""

import concurrent.futures
import hashlib
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
FOLDER = pathlib.Path(os.environ.get("TORCHVISIBILITY_DATA", "~/.cache/torchvisibility")).expanduser()
RASG = "https://github.com/RadioAstronomySoftwareGroup/rasg-datasets"


def files():
    with open(ROOT / "corpus.toml", "rb") as file:
        return tomllib.load(file)["file"]


def unpack(packed, folder):
    """Both kinds of archives refuse names that lead out of the folder."""
    if zipfile.is_zipfile(packed):
        with zipfile.ZipFile(packed) as archive:
            archive.extractall(folder)
    else:
        with tarfile.open(packed) as archive:
            archive.extractall(folder, filter="data")


def fetch(entry):
    """Nothing appears under its final name before it is complete and its checksum is right."""
    target = FOLDER / entry["name"]
    if target.exists():
        return target, "present"
    FOLDER.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=FOLDER) as scratch:
        scratch = pathlib.Path(scratch)
        packed, digest = scratch / "packed", hashlib.sha256()
        request = urllib.request.Request(entry["url"], headers={"User-Agent": "Wget/1.16 (linux-gnu)"})
        with urllib.request.urlopen(request, timeout=120) as answer, open(packed, "wb") as out:
            while block := answer.read(1 << 20):
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"{entry['name']}: the checksum is {digest.hexdigest()}, not {entry['sha256']}")
        if zipfile.is_zipfile(packed) or tarfile.is_tarfile(packed):
            unpack(packed, scratch / "content")
            content = scratch / "content" / entry.get("inside", entry["name"])
        else:
            content = packed
        if not content.exists():
            found = ", ".join(sorted(path.name for path in (scratch / "content").iterdir()))
            raise ValueError(f"{entry['name']}: the archive holds {found}")
        content.rename(target)
    return target, "fetched"


def fetch_rasg():
    """UVFITS, UVH5 and Measurement Sets of the Radio Astronomy Software Group, from their repository."""
    target = FOLDER / "rasg"
    if target.exists():
        return target, "present"
    FOLDER.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=FOLDER) as scratch:
        clone = pathlib.Path(scratch) / "clone"
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", RASG, clone], check=True)
        for packed in clone.glob("**/*.ms*.tar.gz"):
            unpack = ["tar", "--extract", "--gzip", "--no-same-owner", "--file", packed, "--directory", packed.parent]
            subprocess.run(unpack, check=True, stderr=subprocess.DEVNULL)
        shutil.rmtree(clone / ".git")
        clone.rename(target)
    return target, "fetched"


def main(words):
    wanted = [entry for entry in files() if not words or any(word in entry["name"] for word in words)]
    failed = False
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = {pool.submit(fetch, entry): entry["name"] for entry in wanted}
        if not words or "rasg" in words:
            jobs[pool.submit(fetch_rasg)] = "rasg"
        for job in concurrent.futures.as_completed(jobs):
            if error := job.exception():
                failed = True
                print(f"{jobs[job]}: {error}", file=sys.stderr)
            else:
                print(*job.result())
    return failed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
