#!/usr/bin/env python3
"""Summarize the current assessment without modifying its detailed reports."""

import collections
import json
import re
import sys
from pathlib import Path


def main():
    report, workspace = map(Path, sys.argv[1:3])
    pytest_status, mutation_status, results_status = sys.argv[3:6]
    lines = ["Assessment summary", f"Baseline pytest exit: {pytest_status}", "", "Coverage"]
    coverage = workspace / "coverage.json"
    if coverage.exists():
        data = json.loads(coverage.read_text())
        totals = data["totals"]
        lines.append(f"Overall: {totals['percent_covered']:.1f}% (statements and branches)")
        lines.append(f"Statements: {totals['covered_lines']}/{totals['num_statements']}")
        lines.append(f"Branches: {totals.get('covered_branches', 0)}/{totals.get('num_branches', 0)}")
        lines.append("Lowest coverage files:")
        files = sorted(data["files"].items(), key=lambda item: item[1]["summary"]["percent_covered"])
        for name, info in files[:20]:
            lines.append(f"  {name}: {info['summary']['percent_covered']:.1f}%")
        if len(files) > 20:
            lines.append(f"  ... {len(files) - 20} more files in coverage.json")
    else:
        lines.append("Coverage unavailable.")

    lines.extend(["", "Mutation testing", f"Run exit: {mutation_status}", f"Results exit: {results_status}"])
    results = report / "mutmut-results.txt"
    if results_status != "not-run" and results.exists():
        counts = collections.Counter()
        for line in results.read_text(errors="replace").splitlines():
            match = re.match(r"^\s+\S+__mutmut_\d+:\s*(.+?)\s*$", line)
            if match:
                counts[match.group(1)] += 1
        if counts:
            lines.append("Mutants listed by mutmut results:")
            lines.extend(f"  {status}: {count}" for status, count in sorted(counts.items()))
        else:
            lines.append("No mutant results listed; see mutmut-run.txt and mutmut-results.txt.")
    else:
        lines.append("Mutation results unavailable.")
    lines.extend(["", "Detailed reports and retained workspace are in this directory."])
    (report / "summary.txt").write_text("\n".join(lines[:100]) + "\n")


if __name__ == "__main__":
    main()
