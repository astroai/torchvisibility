"""Writes corpus.toml from the manifest of toolviper: the public files that the tests and benchmarks read.

python tools/make_corpus.py manifest.json > corpus.toml
"""

import json
import sys

HEADER = """# Public files for tests and benchmarks. `python tools/corpus.py` fetches them and checks each SHA-256.
# Made by tools/make_corpus.py from the manifest at https://downloadnrao.org/file.download.json, which toolviper uses.
"""


def main(path):
    with open(path) as file:
        manifest = json.load(file)["metadata"]
    print(HEADER)
    for name, entry in manifest.items():
        is_table = entry["dtype"] in ("CASA MS v2", "CASA Cal Table", "Msv4") and entry["mode"] != "NA"
        if not is_table or "image" in entry["path"]:
            continue
        print("[[file]]")
        print(f"name = {json.dumps(name)}")
        print(f"url = {json.dumps('https://downloadnrao.org/' + entry['path'] + '/' + entry['file'])}")
        print(f"sha256 = {json.dumps(entry['hash'])}")
        print(f"telescope = {json.dumps(entry['telescope'])}")
        print(f"kind = {json.dumps({'Msv4': 'ms4', 'CASA MS v2': 'ms2'}.get(entry['dtype'], 'table'))}\n")


if __name__ == "__main__":
    main(sys.argv[1])
