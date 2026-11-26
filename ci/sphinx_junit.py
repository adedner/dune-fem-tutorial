#!/usr/bin/env python3
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

log_path = Path(sys.argv[1])
report_path = Path(sys.argv[2])
doc_status = int(sys.argv[3])
dune_status = int(sys.argv[4])
log_text = log_path.read_text(errors="replace")

suite = ET.Element("testsuite", name="documentation")
tests = failures = 0


def add_failure(classname, name, message, details):
    global tests, failures
    case = ET.SubElement(
        suite, "testcase", classname=classname, name=name
    )
    failure = ET.SubElement(case, "failure", message=message)
    failure.text = details
    tests += 1
    failures += 1


warning_re = re.compile(r"^(.*?):(\d+):\s*WARNING:\s*(.*)$")

for line in log_text.splitlines():
    match = warning_re.match(line)
    if match:
        source, line_number, message = match.groups()
        add_failure(
            "sphinx",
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

suite.set("tests", str(tests))
suite.set("failures", str(failures))
suite.set("errors", "0")

ET.indent(suite, space="  ")
report_path.write_bytes(
    ET.tostring(suite, encoding="utf-8", xml_declaration=True)
)
