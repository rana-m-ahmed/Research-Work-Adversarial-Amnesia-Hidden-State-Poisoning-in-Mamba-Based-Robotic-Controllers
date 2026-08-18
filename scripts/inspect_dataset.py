from pathlib import Path
import json
import sys
from hispa.data.inspection import inspect_hdf5

if len(sys.argv) != 2:
    raise SystemExit("usage: inspect_dataset.py HDF5_PATH")
print(json.dumps(inspect_hdf5(Path(sys.argv[1])), indent=2, sort_keys=True))
