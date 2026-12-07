"""SHA-256 manifest of the development data copied from the AR-LRX repository.

The prediction archives (*.npz) of AR-LRX are not tracked by git, so they are copied
into data/dev/arlrx_results/ (git-ignored). The manifest data/dev/arlrx_results.sha256
IS tracked: it fixes exactly which files the development analyses were computed from.

    python tools/make_dev_manifest.py           # write the manifest
    python tools/make_dev_manifest.py --check   # verify the local copy against it

Text files are hashed with line endings normalised to LF, so the same file gives the
same hash on Windows and Linux checkouts; binary files are hashed byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.paths import DEV_MANIFEST, DEV_RESULTS  # noqa: E402

TEXT_SUFFIXES = {".csv", ".json", ".md", ".log", ".tex", ".txt"}


def file_hash(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def scan() -> dict[str, str]:
    files = sorted(p for p in DEV_RESULTS.rglob("*") if p.is_file())
    return {p.relative_to(DEV_RESULTS).as_posix(): file_hash(p) for p in files}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not DEV_RESULTS.is_dir():
        print(f"missing folder: {DEV_RESULTS}")
        return 1
    current = scan()
    if not args.check:
        lines = [f"{h}  {name}" for name, h in current.items()]
        DEV_MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {DEV_MANIFEST.name}: {len(lines)} files")
        return 0
    expected = {}
    for line in DEV_MANIFEST.read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        expected[name] = h
    missing = sorted(set(expected) - set(current))
    extra = sorted(set(current) - set(expected))
    changed = sorted(n for n in set(expected) & set(current) if expected[n] != current[n])
    for label, names in (("missing", missing), ("not in manifest", extra), ("changed", changed)):
        for n in names:
            print(f"{label}: {n}")
    ok = not (missing or extra or changed)
    print(f"{'OK' if ok else 'MISMATCH'}: {len(expected)} files in manifest, {len(current)} local")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
