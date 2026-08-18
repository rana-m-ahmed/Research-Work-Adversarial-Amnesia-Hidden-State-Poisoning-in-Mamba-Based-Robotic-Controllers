# Gate Specification

All gate records use the `GateResult` schema: gate, decision, repository/config/
dataset/runtime/schema hashes, checkpoint hashes, metrics, thresholds, evidence
paths, exclusions, and UTC timestamp. Omitted required hashes, metrics,
thresholds, or evidence paths yield `INVALID`. The committed state denies every
scientific gate by default.
