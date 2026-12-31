"""Writes LICENSE-CRATES: the licences of all code of other people that is compiled into the wheel.

Run it when Cargo.lock has changed. `--check` only says whether the file is right.

python tools/licences.py [--check]
"""

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTICES = ROOT / "LICENSE-CRATES"
# What a wheel can have, best first. A package that offers several is taken under the first of these.
ALLOWED = ["MIT", "BSD-3-Clause", "BSD-2-Clause", "Zlib", "bzip2-1.0.6", "Apache-2.0"]
ABOUT = """\
These packages of other people are compiled into the library of the wheel. The standard library of Rust is a part of it
too, under the MIT licence, by the authors of libc below.
"""


def cargo(*arguments):
    command = ["cargo", *arguments, "--locked"]
    return subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True).stdout


def packages():
    """What the wheel needs when it runs, on any system: the packages of other people, and the folders of those from the
    same authors, which come from git or are next to this one."""
    wheel = ["--package=torchvisibility", "--features=python", "--target=all", "--edges=normal,no-proc-macro"]
    tree = cargo("tree", *wheel, "--prefix=none")
    needed = {tuple(line.split()[:2]) for line in tree.splitlines() if line}
    known = json.loads(cargo("metadata", "--format-version=1", "--all-features"))["packages"]
    linked = [package for package in known if (package["name"], f"v{package['version']}") in needed]
    if len(linked) != len(needed):
        sys.exit("cargo tree and cargo metadata do not agree about the packages")
    theirs = [package for package in linked if (package["source"] or "").startswith("registry+")]
    manifests = [pathlib.Path(package["manifest_path"]) for package in linked if package not in theirs]
    ours = {next(folder for folder in file.parents if (folder / "LICENSE").is_file()) for file in manifests}
    return sorted(theirs, key=lambda package: package["name"]), ours - {ROOT}


def texts(package, names):
    """The texts of these licences, also that of a library in C which lies in the package."""
    folder = pathlib.Path(package["manifest_path"]).parent
    own = ["license", "license.txt", "copying", *(f"license{sign}{name.lower()}" for name in names for sign in "-.")]
    files = sorted((file for file in folder.iterdir() if file.name.lower() in own), key=lambda file: file.name)
    for inner in sorted(folder.glob("*/")):
        files += [inner / name for name in ("LICENSE", "COPYING") if (inner / name).is_file()][:1]
    return [file.read_text("utf-8") for file in files]


def licence(package, all_of_them):
    """The names of its licences, and their texts. The one of Apache is the same for everybody, so for a package that only
    names it, the text of another one is right."""
    offers = [offer.split(" AND ") for offer in (package["license"] or "").replace("/", " OR ").split(" OR ")]
    offers = [offer for offer in offers if set(offer) <= set(ALLOWED)]
    if not offers:
        sys.exit(f"{package['name']} {package['version']}: a wheel cannot have {package['license']!r}")
    names = min(offers, key=lambda offer: ALLOWED.index(offer[0]))
    same = [other for other in all_of_them if names == other["license"].split(" AND ") == ["Apache-2.0"]]
    found = next(filter(None, (texts(other, names) for other in [package, *same])), None)
    if not found:
        sys.exit(f"{package['name']} {package['version']} has no text of its licence")
    return " AND ".join(names), found


def notices():
    text = ABOUT
    theirs, ours = packages()
    for package in theirs:
        name, found = licence(package, theirs)
        text += f"\n{'=' * 78}\n{package['name']} {package['version']} ({name})\n{package['repository']}\n"
        text += "".join(f"{'-' * 78}\n\n{words.strip()}\n" for words in found)
    # Our own packages can have code that follows that of other people, and say so in such a file.
    for file in sorted(file for folder in ours for file in folder.glob("LICENSE-*") if file.name != NOTICES.name):
        text += f"\n{'=' * 78}\n{file.read_text('utf-8').strip()}\n"
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="write nothing")
    text = notices()
    if not parser.parse_args().check:
        NOTICES.write_text(text, "utf-8")
    elif not NOTICES.is_file() or NOTICES.read_text("utf-8") != text:
        sys.exit(f"{NOTICES.name} is out of date: run python tools/licences.py")


if __name__ == "__main__":
    main()
