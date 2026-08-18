from pathlib import Path
import sys
from hispa.governance.authorization import AuthorizationState

if len(sys.argv) != 2:
    raise SystemExit("usage: check_authorization.py ACTIVITY")
state = AuthorizationState.from_file(Path(__file__).resolve().parents[1] / "configs/governance_state.json")
state.require(sys.argv[1])
print("AUTHORIZED")
