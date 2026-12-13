"""Make a clean zip of the project for another laptop (used by MAKE_TRANSFER_ZIP.cmd).

    python scripts/make_transfer_zip.py [--out ..\\hbu-assistive-transfer.zip] [--no-offline]

Included: the source, configs, models, sample data, docs, the built web client, START_HBU.cmd,
and, for an offline first start, the package wheelhouse (as wheelhouse\\) and the bundled
Python 3.12 runtime (as runtime\\python\\) when they exist in build\\.
Never included: .env (secrets), configs\\*.local.* (this PC's settings), outputs\\ (alert log,
snapshots, activity records: personal data), .venv\\, archive\\, build\\, dist\\, caches and
node_modules\\. START_HBU.cmd on the other laptop installs whatever is missing and starts HBU.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "archive", "build", "dist", "outputs", "node_modules", "__pycache__", ".pytest_cache",
             ".ruff_cache", ".mypy_cache", ".git", "hbu-assistive1", ".claude", ".idea", ".vscode"}  # fmt: skip
SKIP_DIR_PATTERNS = (".venv*", "*.egg-info")
SKIP_FILES = ("*.pyc", "*.local.*", ".coverage", "*.tmp", "*.log")


def include(rel: str) -> bool:
    """Should this project-relative path (forward slashes) go into the transfer zip?"""
    parts = rel.split("/")
    for d in parts[:-1]:
        if d in SKIP_DIRS or any(fnmatch.fnmatch(d, p) for p in SKIP_DIR_PATTERNS):
            return False
    name = parts[-1]
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return False  # secrets never leave this PC
    return not any(fnmatch.fnmatch(name, p) for p in SKIP_FILES)


def project_files(root: Path = ROOT):
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        dirnames[:] = [d for d in dirnames if include(f"{rel_dir}/{d}/x" if rel_dir != "." else f"{d}/x")]
        for f in filenames:
            rel = f if rel_dir == "." else f"{rel_dir}/{f}"
            if include(rel):
                yield Path(dirpath) / f, rel


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "hbu-assistive-transfer.zip")
    ap.add_argument("--no-offline", action="store_true", help="leave out the wheelhouse and the Python runtime")
    args = ap.parse_args()
    out = args.out.resolve()
    if ROOT in out.parents:
        print("Put the zip outside the project folder.")
        return 1
    extras: list[tuple[Path, str]] = []
    if not args.no_offline:
        for src, dest in (
            (ROOT / "build" / "wheelhouse", "wheelhouse"),
            (ROOT / "build" / "payload" / "HBU" / "python", "runtime/python"),
        ):
            if src.is_dir():
                extras += [(p, f"{dest}/{p.relative_to(src).as_posix()}") for p in src.rglob("*") if p.is_file()]
            else:
                print(f"note: {src} not found: the other laptop will need the internet for this part")
    tmp = out.with_suffix(".zip.tmp")
    n, size = 0, 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path, rel in [*project_files(), *extras]:
            z.write(path, f"hbu-assistive/{rel}")
            n += 1
            size += path.stat().st_size
    tmp.replace(out)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    leaked = [x for x in names if x.endswith("/.env") or ".local." in x.rsplit("/", 1)[-1] or "/outputs/" in x]
    if leaked:
        out.unlink()
        print(f"Stopped: private files would have been included: {leaked[:5]}")
        return 1
    print(f"Wrote {out} ({n} files, {size / 1e6:.0f} MB before compression, {out.stat().st_size / 1e6:.0f} MB zip)")
    print("On the other laptop: unzip, open the hbu-assistive folder, double-click START_HBU.cmd.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
