#!/usr/bin/env python3
"""Copy selected tutorial artifacts from a build tree into a source tree."""

import subprocess
import argparse
import glob
import shutil
import sys
from pathlib import Path

def strip_notebook(path: Path) -> None:
    subprocess.run(
        ["nbstripout", "--keep-output", str(path)],
        check=True,
    )

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path,
                        help="Tutorial build's demos/ directory")
    parser.add_argument("--destination", required=True, type=Path,
                        help="Documentation source directory")
    parser.add_argument("files", nargs="+",
                        help="Artifact paths relative to --source")
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    missing = []

    for item in args.files:
        relative = Path(item)

        if relative.is_absolute() or ".." in relative.parts:
            parser.error(f"artifact path must be relative and stay within source: {item}")

        matches = glob.glob(str(source / item), recursive=True)

        # Keep the existing "skip missing files" behavior.
        if not matches:
            missing.append(item)
            continue

        for match in matches:
            src = Path(match).resolve()

            if not src.is_relative_to(source):
                parser.error(f"artifact path escapes source directory: {item}")

            relative_match = src.relative_to(source)
            dst = destination / relative_match

            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
                for notebook in dst.rglob("*.ipynb"):
                    strip_notebook(notebook)
                print(f"Copied directory {relative_match}")
            elif src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                if dst.suffix == ".ipynb":
                    strip_notebook(dst)
                print(f"Copied {relative_match}")

    if missing:
        print("Skipped missing artifacts: " + ", ".join(missing))

    return 0


if __name__ == "__main__":
    sys.exit(main())
