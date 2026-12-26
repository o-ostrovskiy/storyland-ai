"""List every saved region whose name is not true of a town in it (storyland-ai-private#171).

    python scripts/check_region_names.py --cache-dir /app/.cache/discovery
    python scripts/check_region_names.py journeys.json more.json

Reads the discovery cache, or JSON files, and prints one line per mismatch: the
region's name, the title when the file says it, and the reason. In a file it finds
every object with a ``region_name`` and ``cities``, however deep, and takes the
top-level object around it as that region's research. Read only: it changes no
entry, calls no model and searches nothing. Exit code 1 when there is a mismatch,
2 when nothing could be read (so an empty folder never reads as "all fine").

The check is the service's own (``core/guardrails/region_names.py``), so what it
lists is what the service corrects when it serves the entry.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Iterator, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.guardrails.region_names import region_name_problems  # noqa: E402


def regions_in(value: object) -> Iterator[dict]:
    if isinstance(value, dict):
        if value.get("region_name") and isinstance(value.get("cities"), list):
            yield value
            return
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from regions_in(item)


def saved_bundles(cache_dir: str) -> Iterator[Tuple[str, object]]:
    import diskcache

    # A folder with no store would be created empty and read as "nothing wrong".
    if not (Path(cache_dir) / "cache.db").exists():
        return
    with diskcache.Cache(cache_dir) as cache:
        for key in cache.iterkeys():
            yield str(key), cache.get(key)


def file_records(path: str) -> Iterator[Tuple[str, object]]:
    data = json.loads(Path(path).read_text())
    for i, record in enumerate(data if isinstance(data, list) else [data]):
        title = record.get("book_title") or record.get("title") if isinstance(record, dict) else None
        yield f"{path}[{i}]{f' {title}' if title else ''}", record


def mismatches(records: Iterator[Tuple[str, object]]) -> Tuple[int, List[str]]:
    """(regions read, one line per mismatch)."""
    read, lines = 0, []
    for where, record in records:
        for region in regions_in(record):
            read += 1
            # Not the region itself: its own name is no source for its towns.
            research = [v for k, v in record.items() if k != "region_analysis"] if isinstance(record, dict) else []
            for problem in region_name_problems(region, research):
                lines.append(f"{where}: \"{region['region_name']}\": {problem}")
    return read, lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="JSON files with saved regions or journeys")
    parser.add_argument("--cache-dir", help="The discovery cache's folder (CACHE_DIR)")
    args = parser.parse_args(argv)
    if not args.files and not args.cache_dir:
        parser.error("give --cache-dir or at least one JSON file")
    read, lines = 0, []
    sources = [file_records(f) for f in args.files] + ([saved_bundles(args.cache_dir)] if args.cache_dir else [])
    for source in sources:
        n, found = mismatches(source)
        read, lines = read + n, lines + found
    for line in lines:
        print(line)
    print(f"{len(lines)} mismatch(es) in {read} region(s)")
    if not read:
        print("No region was read: check the folder or the files.")
        return 2
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
