"""Generate a portable, no-data implementation QA notebook. No cloud execution."""

import ast
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
text = """from pathlib import Path
import json, subprocess, sys
ROOT = Path.cwd().resolve()
if not (ROOT/'src/hispa/repair/protocol.py').is_file():
    raise RuntimeError('Open this QA notebook from a clean canonical repository checkout.')
if not (ROOT/'protocol/collector-repair/repair-20261008-protocol.json').is_file():
    raise RuntimeError('Repair protocol absent; use the delivered repository.')
result = subprocess.run([sys.executable, '-m', 'hispa.cli.collector_repair', 'protocol',
    '--protocol', str(ROOT/'protocol/collector-repair/repair-20261008-protocol.json')],
    text=True, capture_output=True)
print(result.stdout)
if result.returncode:
    print(result.stderr)
    raise RuntimeError('Implementation protocol QA failed; preserve output.')
print('NO_DATA_READ; NO_TRAINING; NO_GATE_APPROVAL; ORIGINAL_C2_FAIL_PRESERVED')
"""
ast.parse(text)
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
    },
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Collector repair implementation QA\n\nLocal CPU only. Run from the canonical checkout after installing the project. No Datasets, credentials, scientific execution or cloud setup. A draft QA result is not readiness. The physical exporter, expert/oracle checks and study freeze must be implemented and reviewed before a science launcher is delivered.\n"
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": text.splitlines(keepends=True),
        },
    ],
}
out = root / "notebooks/repair/COLLECTOR_REPAIR_IMPLEMENTATION_QA.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8", newline="\n")
