#!/usr/bin/env python3
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

if len(sys.argv) != 5:
    raise SystemExit(
        f"Usage: {sys.argv[0]} LOG_FILE REPORT_FILE DOC_STATUS DUNE_STATUS"
    )

log_path = Path(sys.argv[1])
report_path = Path(sys.argv[2])
doc_status = int(sys.argv[3])
dune_status = int(sys.argv[4])

log_text = log_path.read_text(errors="replace")

# GitLab JUnit reports use a <testsuites> root containing one or more
# <testsuite> elements.
testsuites = ET.Element("testsuites")
suite = ET.SubElement(testsuites, "testsuite", name="documentation")

tests = 0
failures = 0

def add_success(classname, name):
    """Add one successful testcase."""
    global tests

    ET.SubElement(
        suite,
        "testcase",
        classname=classname,
        name=name,
    )
    tests += 1

def message_label(level, message):
    """Use the first two words of the message as its label."""
    words = message.split()
    label = " ".join(words[:2]).rstrip(":,") if words else level.lower()
    return f"sphinx:{level.lower()}:{label}"

# add hints to certain warnings:
hints = {
    "Explicit markup ends without a blank":
        "Hint: this can sometimes be caused by a long reStructuredText "
        "note in a Markdown notebook cell. Try shortening or splitting "
        "the note.",
}

def add_failure(classname, name, message, details):
    """Add one failed testcase, with a unique name."""
    global tests, failures

    unique_name = f"{name} [case {tests + 1}]"
    case = ET.SubElement(
        suite,
        "testcase",
        classname=classname,
        name=unique_name,
    )
    failure = ET.SubElement(case, "failure", message=message)

    for key, hint in hints.items():
        if key.upper() in message.upper():
            details += "\n" + hint
            break

    failure.text = details

    tests += 1
    failures += 1

# Match Sphinx warnings/errors, with or without a source location, e.g.:
# /path/to/file.rst:61: WARNING: ...
# WARNING: ...
# /path/to/file.rst:81: ERROR: ...
message_re = re.compile(
    r"^(?:(.*?):(\d+):\s*)?(WARNING|ERROR):\s*(.*)$"
)

for line in log_text.splitlines():
    match = message_re.match(line)
    if match:
        source, line_number, level, message = match.groups()

        label = message_label(level, message)

        if source and line_number:
            name = f"{source}:{line_number}"
        else:
            name = level.lower()

        add_failure(
            label,
            f"{level}: {name}",
            message,
            line,
        )

if dune_status != 0:
    add_failure(
        "dunecontrol",
        "dunecontrol --current all",
        f"Command exited with status {dune_status}",
        f"dunecontrol --current all exited with status {dune_status}",
    )

if doc_status != 0:
    add_failure(
        "sphinx",
        "make doc",
        f"make doc exited with status {doc_status}",
        log_text or f"make doc exited with status {doc_status}",
    )

if tests == 0:
    add_success(
        "sphinx",
        "documentation build completed without warnings",
    )

suite.set("tests", str(tests))
suite.set("failures", str(failures))
suite.set("errors", "0")

ET.indent(testsuites, space="  ")
report_path.write_bytes(
    ET.tostring(testsuites, encoding="utf-8", xml_declaration=True)
)
sys.exit(1 if failures else 0)
