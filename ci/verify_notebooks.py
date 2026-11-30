#!/usr/bin/env python3
"""Verify selected outputs of executed Jupyter notebooks.

Each notebook may contain code cells with Jupytext metadata such as:

    # %% {"verification": ("rel-error", "equality")}

The tuple is interpreted as:

    (verification_id, verification_type)

For example:

    # %% {"verification": ("energy", "equality")}

The reference file for:

    <nbdir>/foo_nb.ipynb

is:

    <checkdir>/foo_check.json

Reference files are maintained automatically:

* new verification IDs are added;
* verification IDs no longer present in the notebook are removed;
* existing reference values are never changed automatically.

An existing result that differs from the reference causes verification
to fail.

A JUnit XML report is also written for use by GitLab CI.

If --targets is supplied, only the corresponding notebooks are checked
and included in the JUnit report. A target named "foo" corresponds to:

    <nbdir>/foo_nb.ipynb

If --targets is omitted, all *_nb.ipynb files in the directory are checked.

If --failed-targets are supplied, any target in that list is marked as
having failed to be generated. Its existing notebook, if any, is not
read or verified.
"""

import argparse
import json
import sys
import xml.etree.ElementTree as ET

from pathlib import Path

def verify_exact(actual, reference):
    return actual == reference

VERIFICATION_FUNCTIONS = {
    "equality": verify_exact,
}
SUPPORTED_TYPES = set(VERIFICATION_FUNCTIONS)

def get_cell_output(cell):
    """Return the textual output of a notebook cell.

    Stream, execute_result and display_data outputs containing text/plain
    are supported. The textual representations are concatenated in the
    order in which the outputs occur.
    """
    parts = []

    for output in cell.get("outputs", []):
        output_type = output.get("output_type")

        if output_type == "stream":
            text = output.get("text", "")

        elif output_type in {"execute_result", "display_data"}:
            text = output.get("data", {}).get("text/plain", "")

        else:
            continue

        if isinstance(text, list):
            text = "".join(text)

        if isinstance(text, str):
            parts.append(text)

    return "".join(parts)


def get_verification(cell):
    """Return (identifier, verification_type), or None."""
    verification = cell.get("metadata", {}).get("verification")

    if verification is None:
        return None

    if (
        not isinstance(verification, list)
        or len(verification) != 2
        or not all(isinstance(value, str) for value in verification)
    ):
        raise ValueError(
            "verification metadata must be a two-element sequence of strings"
        )

    return verification[0], verification[1]

def write_check_file(path, reference):
    """Write a check file in stable JSON format."""
    temporary = path.with_name(path.name + ".tmp")

    try:
        with temporary.open("w", encoding="utf-8") as f:
            json.dump(
                reference,
                f,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
            f.write("\n")

        temporary.replace(path)

    finally:
        temporary.unlink(missing_ok=True)

def check_notebook(path, checkdir, update=False):
    """Check one notebook.

    Returns a dictionary containing the results needed for the report.
    """
    with path.open(encoding="utf-8") as f:
        notebook = json.load(f)

    checks = {}
    errors = []

    for cell_number, cell in enumerate(
        notebook.get("cells", []), start=1
    ):
        try:
            verification = get_verification(cell)
        except ValueError as exc:
            errors.append(
                f"cell {cell_number}: invalid verification metadata: {exc}"
            )
            continue

        if verification is None:
            continue

        identifier, verification_type = verification

        if identifier in checks:
            errors.append(
                f"cell {cell_number}: duplicate verification identifier "
                f"{identifier!r}"
            )
            continue

        if verification_type not in SUPPORTED_TYPES:
            errors.append(
                f"cell {cell_number}: unsupported verification type "
                f"{verification_type!r}"
            )
            continue

        checks[identifier] = {
            "type": verification_type,
            "output": get_cell_output(cell),
            "cell": cell_number,
        }

    check_path = checkdir / (
        path.stem.removesuffix("_nb") + "_check.json"
    )

    results = {
        "path": path,
        "check_path": check_path,
        "checks": [],
        "new": [],
        "removed": [],
        "errors": errors,
        "failed": False,
    }

    if errors:
        results["failed"] = True
        return results

    if not check_path.exists():
        reference = {
            identifier: item["output"]
            for identifier, item in checks.items()
        }

        write_check_file(check_path, reference)

        results["new"] = list(checks)
        results["checks"] = [
            {
                "identifier": identifier,
                "status": "new",
                "expected": None,
                "actual": item["output"],
            }
            for identifier, item in checks.items()
        ]

        return results

    with check_path.open(encoding="utf-8") as f:
        reference = json.load(f)

    if not isinstance(reference, dict):
        results["errors"].append(
            f"{check_path.name}: expected a JSON object"
        )
        results["failed"] = True
        return results

    updated_reference = dict(reference)

    for identifier, item in checks.items():
        actual = item["output"]
        verification_type = item["type"]

        if identifier not in reference:
            updated_reference[identifier] = actual

            results["new"].append(identifier)
            results["checks"].append(
                {
                    "identifier": identifier,
                    "status": "new",
                    "expected": None,
                    "actual": actual,
                }
            )

        elif VERIFICATION_FUNCTIONS[verification_type]( actual, reference[identifier] ):
            results["checks"].append(
                {
                    "identifier": identifier,
                    "status": "pass",
                    "expected": reference[identifier],
                    "actual": actual,
                }
            )

        elif update:
            updated_reference[identifier] = actual
            results["checks"].append(
                {
                    "identifier": identifier,
                    "status": "updated",
                    "expected": reference[identifier],
                    "actual": actual,
                }
            )

        else:
            results["failed"] = True
            results["checks"].append(
                {
                    "identifier": identifier,
                    "status": "fail",
                    "expected": reference[identifier],
                    "actual": actual,
                }
            )

    for identifier in reference:
        if identifier not in checks:
            del updated_reference[identifier]
            results["removed"].append(identifier)

    if updated_reference != reference:
        write_check_file(check_path, updated_reference)

    return results

##############################################################

def print_results(results):
    """Print a human-readable report."""
    print()
    print(results["path"].name)

    for error in results["errors"]:
        print(f"  ERROR   {error}")

    for item in results["checks"]:
        identifier = item["identifier"]
        status = item["status"]

        if status == "pass":
            print(f"  PASS    {identifier}")

        elif status == "fail":
            print(f"  FAIL    {identifier}")
            print(f"          expected: {item['expected']!r}")
            print(f"          actual:   {item['actual']!r}")

        elif status == "new":
            print(f"  NEW     {identifier}")

        elif status == "updated":
            print(f"  UPDATE  {identifier}")

    for identifier in results["removed"]:
        print(f"  REMOVE  {identifier}")


def junit_failure_message(item):
    return (
        f"Expected: {item['expected']!r}\n"
        f"Actual:   {item['actual']!r}"
    )

def write_junit_report(path, results):
    """Write JUnit XML for GitLab."""
    total = 0
    failures = 0
    errors = 0

    suites = ET.Element("testsuites")

    for result in results:
        suite = ET.SubElement(
            suites,
            "testsuite",
            {"name": result["path"].name},
        )

        failed_checks = [
            item for item in result["checks"]
            if item["status"] == "fail"
        ]

        if result.get("generation_failed"):
            testcase = ET.SubElement(
                suite,
                "testcase",
                {
                    "classname": "tutorial",
                    "name": result["path"].name,
                },
            )

            failure = ET.SubElement(
                testcase,
                "failure",
                {"message": "notebook failed to be generated"},
            )

            failure.text = (
                f"Target '{result['path'].name.removesuffix('_nb.ipynb')}' "
                "failed during artifact generation. "
                "See the CI job log for the build error."
            )
  
            total += 1
            failures += 1

        elif result["errors"]:
            for error in result["errors"]:
                testcase = ET.SubElement(
                    suite,
                    "testcase",
                    {
                        "classname": result["path"].name,
                        "name": error,
                    },
                )
                ET.SubElement(
                    testcase,
                    "error",
                    {"message": error},
                )

                total += 1
                errors += 1

        elif failed_checks:
            for item in failed_checks:
                testcase = ET.SubElement(
                    suite,
                    "testcase",
                    {
                        "classname": result["path"].name,
                        "name": item["identifier"],
                    },
                )

                failure = ET.SubElement(
                    testcase,
                    "failure",
                    {"message": "verification output differs"},
                )
                failure.text = junit_failure_message(item)

                total += 1
                failures += 1

        else:
            # The notebook passed all verification checks.
            testcase = ET.SubElement(
                suite,
                "testcase",
                {
                    "classname": result["path"].name,
                    "name": "notebook",
                },
            )

            total += 1

    suites.set("tests", str(total))
    suites.set("failures", str(failures))
    suites.set("errors", str(errors))

    tree = ET.ElementTree(suites)
    tree.write(
        path,
        encoding="utf-8",
        xml_declaration=True,
    )

def get_notebooks(directory, targets):
    """Return the notebooks to verify."""
    if targets:
        return sorted(
            (directory / f"{target}_nb.ipynb" for target in targets),
            key=lambda path: path.name,
        )

    return sorted(directory.glob("*_nb.ipynb"))

def target_from_notebook(path):
    return path.name.removesuffix("_nb.ipynb")

def main():
    parser = argparse.ArgumentParser(
        description="Verify selected outputs of executed notebooks."
    )

    parser.add_argument(
        "mode",
        nargs="?",
        choices=["update","check"],
        help="check: verifies current entries, adds new one, and removes unused entries\n"
             "update: regenerate json file",
        default="check",
    )

    parser.add_argument(
        "--nbdir",
        type=Path,
        help="Directory containing *_nb.ipynb files",
        default=Path("doc/artifacts"),
    )

    parser.add_argument(
        "--checkdir",
        type=Path,
        help="Directory containing *.check json files",
        default=Path("doc/checks"),
    )

    parser.add_argument(
        "--targets",
        nargs="+",
        help=(
            "Tutorial targets to verify. Each target foo corresponds to "
            "<directory>/foo_nb.ipynb. If omitted, all notebooks are verified."
        ),
    )

    parser.add_argument(
        "--failed-targets",
        nargs="*",
        default=[],
        help=(
            "Tutorial targets to be marked as having failed to be generated"
        ),
    )

    parser.add_argument(
        "--junit",
        type=Path,
        default=Path("notebook-verification.xml"),
        help="JUnit XML output path",
    )

    args = parser.parse_args()

    # note that this will include the failed notebooks since their
    # artifacts exist in the doc/artifacts folder
    notebooks = get_notebooks(args.nbdir, args.targets)
    failed_targets = set(args.failed_targets or [])

    if not notebooks:
        print(f"No *_nb.ipynb files found in {args.nbdir}")
        write_junit_report(args.junit, [])
        return 0

    args.checkdir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for notebook in notebooks:
        target = target_from_notebook(notebook)

        if target in failed_targets:
            result = {
                "path": notebook,
                "check_path": None,
                "checks": [],
                "new": [],
                "removed": [],
                "errors": [],
                "failed": True,
                "generation_failed": True,
            }
        elif not notebook.is_file():
            result = {
                "path": notebook,
                "check_path": None,
                "checks": [],
                "new": [],
                "removed": [],
                "errors": [f"notebook not found: {notebook}"],
                "failed": True,
            }
        else:
            try:
                result = check_notebook(notebook, args.checkdir, args.mode=="update")
            except Exception as exc:
                error = f"could not process {notebook}: {type(exc).__name__}: {exc}"
                result = {
                    "path": notebook,
                    "check_path": None,
                    "checks": [],
                    "new": [],
                    "removed": [],
                    "errors": [error],
                    "failed": True,
            }

        all_results.append(result)
        print_results(result)

    write_junit_report(args.junit, all_results)

    failed = any(result["failed"] for result in all_results)

    print()
    print("Notebook verification summary")
    print("==============================")

    n_pass = sum(
        item["status"] == "pass"
        for result in all_results
        for item in result["checks"]
    )

    n_fail = sum(
        item["status"] == "fail"
        for result in all_results
        for item in result["checks"]
    )

    n_new = sum(len(result["new"]) for result in all_results)
    n_removed = sum(len(result["removed"]) for result in all_results)
    n_errors = sum(len(result["errors"]) for result in all_results)

    print(f"  passed:  {n_pass}")
    print(f"  failed:  {n_fail}")
    print(f"  new:     {n_new}")
    print(f"  removed: {n_removed}")
    print(f"  errors:  {n_errors}")

    if failed:
        print()
        print("Verification FAILED")
        return 1

    print()
    print("Verification PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
