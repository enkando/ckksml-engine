"""Writes THIRD_PARTY_LICENSES.txt: the licenses of every Rust crate linked into the Python package.

    python ci/third_party_licenses.py            # rewrite the file
    python ci/third_party_licenses.py --check    # fail if the file is not up to date

Needs cargo. Crates that offer a choice of licenses are used under all the texts they carry.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "THIRD_PARTY_LICENSES.txt"
RULE = "=" * 80
PYTHON, WEB = "ckksml-engine-python", "ckksml-engine-wasm"
TARGETS = (
    ("x86_64-unknown-linux-gnu", PYTHON),
    ("aarch64-unknown-linux-gnu", PYTHON),
    ("x86_64-pc-windows-msvc", PYTHON),
    ("x86_64-apple-darwin", PYTHON),
    ("aarch64-apple-darwin", PYTHON),
    ("wasm32-unknown-unknown", WEB),
)


def cargo(*arguments: str) -> str:
    run = subprocess.run(["cargo", *arguments], cwd=ROOT, check=True, capture_output=True, encoding="utf-8")
    return run.stdout


def linked() -> set[tuple[str, str]]:
    """(name, version) of the crates in the package, on any platform; build tools and macros are not in it."""
    found = set()
    for target, package in TARGETS:
        tree = cargo("tree", "--locked", "-p", package, "-e", "normal,no-proc-macro", "--target", target)
        for line in tree.splitlines():
            name, version = line.lstrip("│├└─ ").split()[:2]
            found.add((name, version.removeprefix("v")))
    return {(name, version) for name, version in found if not name.startswith("ckksml-engine")}


def render() -> str:
    packages = json.loads(cargo("metadata", "--locked", "--format-version", "1"))["packages"]
    where = {(p["name"], p["version"]): p for p in packages}
    parts = ["The Python package of ckksml-engine links the following Rust crates. Their licenses follow.\n"]
    for key in sorted(linked()):
        directory = Path(where[key]["manifest_path"]).parent
        files = [
            f
            for f in sorted(directory.iterdir())
            if f.is_file() and f.name.upper().startswith(("LICENSE", "LICENCE", "NOTICE", "COPYRIGHT", "UNLICENSE"))
        ]
        if not files:
            raise SystemExit(f"no license file in {key[0]} {key[1]}")
        text = "\n\n".join(f.read_text(encoding="utf-8").replace("\r\n", "\n").strip("\n") for f in files)
        parts.append(f"{RULE}\n{key[0]} {key[1]} ({where[key]['license']})\n{RULE}\n{text}\n")
    return "\n".join(parts)


if __name__ == "__main__":
    expected = render()
    if "--check" not in sys.argv:
        TARGET.write_text(expected, encoding="utf-8", newline="\n")
    elif not TARGET.exists() or TARGET.read_text(encoding="utf-8") != expected:
        raise SystemExit("THIRD_PARTY_LICENSES.txt is not up to date: run python ci/third_party_licenses.py")
