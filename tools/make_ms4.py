"""Converts the Measurement Sets of the corpus to version 4 with xradio, so that the tests can compare both.

python tools/make_ms4.py [NAME...]    all of them, or those whose name contains one of these words
"""

import concurrent.futures
import logging
import os
import pathlib
import shutil
import sys
import warnings

FOLDER = pathlib.Path(os.environ.get("TORCHVISIBILITY_DATA", "~/.cache/torchvisibility")).expanduser()


def convert(source):
    from xradio.measurement_set import convert_msv2_to_processing_set

    warnings.filterwarnings("ignore")
    logging.disable()
    target = FOLDER / "ms4" / f"{source.name.split('.ms')[0]}.ps.zarr"
    if target.exists():
        return target, "present"
    # Nothing has its final name before it is complete.
    part = target.with_name(f"part-{target.name}")
    shutil.rmtree(part, ignore_errors=True)
    try:
        convert_msv2_to_processing_set(in_file=str(source), out_file=str(part))
        part.rename(target)
    except Exception as error:  # some are not complete enough for xradio
        shutil.rmtree(part, ignore_errors=True)
        return target, f"xradio cannot convert it: {error!r}"[:200]
    return target, "converted"


def main(words):
    (FOLDER / "ms4").mkdir(exist_ok=True)
    found = [path.parent for path in [*FOLDER.glob("*/table.dat"), *FOLDER.glob("rasg/visibility_data/*/*/table.dat")]]
    sources = [path for path in found if ".ms" in path.name and (not words or any(word in path.name for word in words))]
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        for target, state in pool.map(convert, sorted(sources)):
            print(f"{target.name}: {state}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
