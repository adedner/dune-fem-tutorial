#!/usr/bin/env python3
"""Copy selected tutorial artifacts from a build tree into a source tree."""

import argparse
import base64
import glob
import json
import os
import shutil
import stat
import subprocess
import sys

from io import BytesIO
from pathlib import Path

from PIL import Image


def normalize_notebook_streams(path: Path) -> bool:
    """
    Canonicalize notebook outputs.

    Code cells always have an 'outputs' list.
    Non-code cells never have an 'outputs' field.

    Adjacent stream outputs with the same stream name are merged.
    """
    with path.open(encoding="utf-8") as f:
        notebook = json.load(f)

    changed = False

    for cell in notebook.get("cells", []):
        cell_type = cell.get("cell_type")

        if cell_type != "code":
            # 'outputs' is not a valid cell field for markdown/raw cells.
            if "outputs" in cell:
                del cell["outputs"]
                changed = True
            continue

        # Canonical representation for code cells:
        # always have an outputs list, even when it is empty.
        outputs = cell.get("outputs", [])

        # Be defensive about malformed/null output fields.
        if not isinstance(outputs, list):
            outputs = []

        merged = []

        for output in outputs:
            if output.get("output_type") == "stream":
                text = output.get("text", [])
                if isinstance(text, list):
                    output["text"] = ["".join(text)]
                elif isinstance(text, str):
                    output["text"] = [text]
                else:
                    output["text"] = []
            if (
                merged
                and output.get("output_type") == "stream"
                and merged[-1].get("output_type") == "stream"
                and output.get("name") == merged[-1].get("name")
            ):
                previous = merged[-1]
                old_text = previous.get("text", [])
                new_text = output.get("text", [])

                if isinstance(old_text, list):
                    old_text = "".join(old_text)
                elif not isinstance(old_text, str):
                    old_text = ""

                if isinstance(new_text, list):
                    new_text = "".join(new_text)
                elif not isinstance(new_text, str):
                    new_text = ""

                previous["text"] = [old_text + new_text]
                changed = True
            else:
                merged.append(output)

        if cell.get("outputs") != merged:
            cell["outputs"] = merged
            changed = True

    if changed:
        with path.open("w", encoding="utf-8") as f:
            json.dump(notebook, f, indent=1, ensure_ascii=False)
            f.write("\n")

    return changed


def normalize_notebook_images(path: Path) -> bool:
    """
    Canonicalize embedded JPEG image data.

    Images are re-encoded using fixed JPEG parameters. The notebook is
    only rewritten if the resulting base64 data differs from the
    existing data.
    """
    with path.open(encoding="utf-8") as f:
        notebook = json.load(f)

    changed = False

    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            data = output.get("data", {})

            encoded_data = data.get("image/jpeg")
            if not encoded_data:
                continue

            # Notebook JSON sometimes represents binary/text data as a
            # list of strings. Canonicalize that to one string.
            encoded = (
                "".join(encoded_data)
                if isinstance(encoded_data, list)
                else encoded_data
            )

            if not isinstance(encoded, str):
                continue

            try:
                image_bytes = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError):
                # Leave malformed/non-base64 data untouched.
                continue

            with Image.open(BytesIO(image_bytes)) as image:
                image.load()

                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")

                buffer = BytesIO()
                image.save(
                    buffer,
                    format="JPEG",
                    quality=95,
                    subsampling=0,
                    optimize=False,
                    progressive=False,
                )

            normalized_encoded = base64.b64encode(
                buffer.getvalue()
            ).decode("ascii")

            if normalized_encoded != encoded:
                data["image/jpeg"] = normalized_encoded
                changed = True
            elif isinstance(encoded_data, list):
                # Even if the decoded image is already canonical, make the
                # JSON representation canonical too.
                data["image/jpeg"] = encoded
                changed = True

    if changed:
        with path.open("w", encoding="utf-8") as f:
            json.dump(notebook, f, indent=1, ensure_ascii=False)
            f.write("\n")

    return changed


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
        with Image.open(path) as image:
            buffer = BytesIO()
            image.save(buffer, format="PNG", optimize=False)
            normalized = buffer.getvalue()

        with path.open("rb") as f:
            original = f.read()

        if normalized != original:
            temp = path.with_name(path.name + ".tmp")
            try:
                with temp.open("wb") as f:
                    f.write(normalized)
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)


# this replicates shutil.copytree but avoids copying folder metadata like
# permissions because that could fail if permissions can not be changed for
# existing directories by the user
def copy_tree(src: Path, dest: Path) -> None:
    for source_dir, _, filenames in os.walk(src):
        source_dir = Path(source_dir)
        relative_dir = source_dir.relative_to(src)
        destination_dir = dest / relative_dir
        destination_dir.mkdir(parents=True, exist_ok=True)

        for filename in filenames:
            source_file = source_dir / filename
            destination_file = destination_dir / filename
            shutil.copyfile(source_file, destination_file)
            normalize(destination_file)

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Tutorial build's demos/ directory",
    )
    parser.add_argument(
        "--destination",
        required=True,
        type=Path,
        help="Documentation source directory",
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Artifact paths relative to --source",
    )
    args = parser.parse_args()

    source = args.source.resolve()
    destination = args.destination.resolve()
    missing = []

    for item in args.files:
        relative = Path(item)

        if relative.is_absolute() or ".." in relative.parts:
            parser.error(
                f"artifact path must be relative and stay within source: {item}"
            )

        matches = glob.glob(str(source / item), recursive=True)

        # Keep the existing "skip missing files" behavior.
        if not matches:
            missing.append(item)
            continue

        for match in matches:
            src = Path(match).resolve()

            if not src.is_relative_to(source):
                parser.error(
                    f"artifact path escapes source directory: {item}"
                )

            relative_match = src.relative_to(source)
            dst = destination / relative_match

            if src.is_dir():
                copy_tree(src, dst)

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
