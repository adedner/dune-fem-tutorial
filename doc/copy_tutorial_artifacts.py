#!/usr/bin/env python3
"""Copy selected tutorial artifacts from a build tree into a source tree."""

import argparse
import base64
import glob
import json
import os
import shutil
import subprocess
import sys

from io import BytesIO
from PIL import Image
from pathlib import Path

def normalize_notebook_streams(path):
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    changed = False

    for cell in nb.get("cells", []):
        # "outputs" is a code-cell field.  Do not add it to markdown/raw/etc.
        if cell.get("cell_type") != "code":
            if "outputs" in cell:
                del cell["outputs"]
                changed = True
            continue

        # Canonical representation for code cells:
        # they always have an outputs list.
        outputs = cell.get("outputs", [])

        merged = []
        for output in outputs:
            if (
                merged
                and output.get("output_type") == "stream"
                and merged[-1].get("output_type") == "stream"
                and output.get("name") == merged[-1].get("name")
            ):
                previous = merged[-1]
                old_text = previous.get("text", [])
                new_text = output.get("text", [])

                if isinstance(old_text, str):
                    old_text = [old_text]
                if isinstance(new_text, str):
                    new_text = [new_text]

                previous["text"] = old_text + new_text
                changed = True
            else:
                merged.append(output)

        if cell.get("outputs") != merged:
            cell["outputs"] = merged
            changed = True

    if changed:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
            f.write("\n")

    return changed

def normalize_notebook_images(path: Path) -> None:
    with path.open(encoding="utf-8") as f:
        notebook = json.load(f)

    changed = False

    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            data = output.get("data", {})

            # for mime, fmt in (("image/png", "PNG"), ("image/jpeg", "JPEG")):
            for mime, fmt in (("image/jpeg", "JPEG"),):
                encoded_data = data.get(mime)
                if not encoded_data:
                    continue

                encoded = (
                    "".join(encoded_data)
                    if isinstance(encoded_data, list)
                    else encoded_data
                )
                image_bytes = base64.b64decode(encoded)

                with Image.open(BytesIO(image_bytes)) as image:
                    image.load()

                    buffer = BytesIO()
                    if fmt == "JPEG":
                        # JPEG does not support alpha; matplotlib output is
                        # typically RGB already.
                        if image.mode not in ("RGB", "L"):
                            image = image.convert("RGB")
                        image.save(
                            buffer,
                            format="JPEG",
                            quality=95,
                            subsampling=0,
                            optimize=False,
                            progressive=False,
                        )
                    else:
                        image.save(buffer, format="PNG", optimize=False)

                data[mime] = base64.b64encode(buffer.getvalue()).decode("ascii")
                changed = True

    if changed:
        with path.open("w", encoding="utf-8") as f:
            json.dump(notebook, f, indent=1, ensure_ascii=False)
            f.write("\n")

def normalize(path: Path) -> None:
    suffix = path.suffix.lower()

    if suffix == ".ipynb":
        subprocess.run(
            ["nbstripout", "--keep-output", str(path)],
            check=True,
        )
        normalize_notebook_streams(path)
        normalize_notebook_images(path)

    elif suffix == ".png":
        temp = path.with_name(path.name + ".tmp")
        try:
            with Image.open(path) as image:
                image.save(temp, format="PNG", optimize=False)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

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
                for f in dst.rglob("*"):
                    if f.is_file():
                        normalize(f)
                print(f"Copied directory {relative_match}")
            elif src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
                normalize(dst)
                print(f"Copied {relative_match}")

    if missing:
        print("Skipped missing artifacts: " + ", ".join(missing))

    return 0


if __name__ == "__main__":
    sys.exit(main())
