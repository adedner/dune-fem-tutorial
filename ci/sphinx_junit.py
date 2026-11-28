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

def warning_label(message):
    """Use the first two words of the warning as its label."""
    words = message.split()
    label = " ".join(words[:2]).rstrip(":,") if words else "warning"
    return "sphinx:" + label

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
    failure.text = details

    tests += 1
    failures += 1


# Match Sphinx warnings such as:
# /path/to/file.rst:61: WARNING: ... [toc.not_readable]
warning_re = re.compile(r"^(.*?):(\d+):\s*WARNING:\s*(.*)$")

for line in log_text.splitlines():
    match = warning_re.match(line)
    if match:
        source, line_number, message = match.groups()
        label = warning_label(message)
        add_failure(
            label,
            f"{source}:{line_number}",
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
