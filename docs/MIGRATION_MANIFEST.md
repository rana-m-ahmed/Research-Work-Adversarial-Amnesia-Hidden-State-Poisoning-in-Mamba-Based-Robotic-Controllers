# Migration Manifest

No v2 implementation file is copied into active v3.1. This manifest is the
whitelist boundary; an item becomes reusable only after its row is completed
with the old commit, new tests, and attribution.

| Component | Old commit | Old path | New path | Reuse justification | Required tests | Status |
|---|---|---|---|---|---|---|
| SHA-256 utility | pending | v2 forensic reference only | `hispa.artifacts.records` | Generic, independently reconstructed | deterministic hash, stale record | reconstructed, no copy |
| Configuration loading | pending | v2 forensic reference only | `hispa.config` | Generic, independently reconstructed | reject unknown/missing fields | reconstructed, no copy |
| HDF5 metadata inspection | pending | v2 forensic reference only | `hispa.data.inspection` | Generic, independently reconstructed | missing file, real fixture | reconstructed, no copy |
| Schema generation | n/a | prohibited v2 path | `hispa.observations.schema` | Must derive canonical order | permutation, 54/56-D, known vector | rewritten |
| Simulator/controller/gripper | n/a | prohibited v2 path | `hispa.environment`, `hispa.controllers` | Semantics drift | native qualification | not implemented |
| Mamba/model/loss/action decoder | n/a | prohibited v2 path | `hispa.models`, `hispa.mamba_reference` | Independent official parity required | delta bias/cache/reset/loss tests | not implemented |
| Gates/attacks/statistics | n/a | prohibited v2 path | `hispa.governance`, `hispa.attacks`, `hispa.statistics` | Fail-closed reimplementation | authorization/control tests | governance only |

Anything not explicitly listed is rejected from migration. Old gate outputs and
checkpoints are permanently rejected as v3 evidence.
