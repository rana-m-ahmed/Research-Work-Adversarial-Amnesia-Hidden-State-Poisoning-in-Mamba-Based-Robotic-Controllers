"""Hash a small artifact without writing scientific evidence."""
from pathlib import Path
import sys
from hispa.artifacts.records import sha256_file

if len(sys.argv) != 2:
    raise SystemExit("usage: hash_artifacts.py PATH")
print(sha256_file(Path(sys.argv[1])))
