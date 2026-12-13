"""Table of the bundled packages and their licences, from the installed package metadata.

    python scripts/third_party_licenses.py installer/requirements-lock.txt THIRD_PARTY_LICENSES.md

Reads License-Expression / License / classifiers of each pinned package in the current
environment; "unknown" means the metadata does not say (check the package's own files).
"""

from __future__ import annotations

import importlib.metadata as md
import sys
from pathlib import Path

AGPL = "AGPL-3.0: see LICENSES.md (closed commercial use needs an Ultralytics Enterprise licence)"
FLAGS = {"ultralytics": AGPL, "ultralytics-thop": AGPL, "ultralytics-platform": AGPL}


def licence(dist: md.Distribution) -> str:
    meta = dist.metadata
    expr = meta.get("License-Expression")
    if expr:
        return expr
    classifiers = [c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    if classifiers:
        return "; ".join(dict.fromkeys(classifiers))
    text = (meta.get("License") or "").strip().splitlines()
    return text[0][:80] if text else "unknown"


def main() -> None:
    lock, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = ["# Third-party packages bundled with HBU Fall Monitor", "",
            "Generated from the package metadata at build time. Python itself: PSF License.", "",
            "| package | version | licence |", "|---|---|---|"]  # fmt: skip
    for line in lock.read_text(encoding="utf-8").splitlines():
        if "==" not in line or line.startswith("#"):
            continue
        name, version = line.split("==", 1)
        try:
            lic = licence(md.distribution(name))
        except md.PackageNotFoundError:
            lic = "unknown"
        flag = FLAGS.get(name.lower())
        rows.append(f"| {name} | {version} | {lic}{' **' + flag + '**' if flag else ''} |")
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{out} ({len(rows) - 6} packages)")


if __name__ == "__main__":
    main()
