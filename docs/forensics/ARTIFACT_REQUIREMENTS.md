# Collector Forensic Artifact Requirements

## Immutable and hash-locked inputs

The four-file collector bundle must contain only `collector_policy.pth`, `frozen_bc_rnn_config.json`, `collector_training.log`, and `collector_training_provenance.json`; each file must match its v4 SHA-256. The original qualification run must be the tracked run `20260819T182222Z`. Private qualification states/XML and the determinism canary must match the hashes in its collector manifest. No substitute directory, checkpoint, or state namespace is accepted.

## Large Kaggle-only inputs

| Input | Purpose | Must not be committed |
|---|---|---|
| `qualification_states.json` | exposed v4 state/XML diagnosis only | yes |
| determinism canary HDF5 | fixed-action simulator isolation | yes |
| `collector_training_derived.hdf5` | hybrid observation/action/loss audit | yes |
| original legacy HDF5 | matched observation and transition audit | yes |
| checkpoint training artifacts, if dynamic loss replay needs them | exact epoch-450 reconstruction | yes |

The old 50 states are excluded from any future qualification namespace.

## Required outputs

Each run contains `manifest.json`, task-specific JSON/CSV/Markdown artifacts, content-addressed arrays where necessary, and `artifact_hashes.sha256`. Missing values are `null` or explicit `UNRESOLVED`, never zero. No synthetic fixture may enter a real forensic run.

## Telemetry completeness

Every policy timestep records identities, raw and transformed observations, GMM parameters when applicable, every action-pipeline boundary, lossless validator reasons, recurrent state hashes, RNG hashes, deterministic-runtime flags, and simulator pre/post state. The original action is recorded before validation and before any diagnostic counterfactual.

## Retention and delivery

Forensic runs are append-never, write-once directories. Optional Git delivery is disabled unless `ALLOW_FORENSIC_PUSH=1`, permits only the selected run directory, rejects HDF5/checkpoints/secrets/blobs above 50 MiB, requires a fast-forward-clean base, and verifies the remote commit.
# Recovery additions

Candidate F03 must retain the candidate input-lock attestation, training-only action support and observation-shift tables, all validation-transition metrics, the three-replica summary and classification, per-trajectory dynamic loss reconstruction, loss concentration, deterministic GMM parameter/action-residual diagnostics, and `candidate_f03_decision.json`.

Candidate F04 must retain the exact policy/config identity, complete condition telemetry (gzip-compressed JSONL is allowed), restorable per-state RNG snapshots, condition summaries, causal conclusions, and the hash ledger. The offline clipping counterfactual must explicitly record `environment_stepped=false`.

Revised F05 must bind the exact F01, F02, candidate F03, and F04 run IDs and ledgers, record an evidence class for each conclusion, preserve historical training provenance as unresolved, and authorize nothing.

HDF5 datasets, checkpoints, qualification states, model XML payloads, secrets, and any individual blob above 50 MiB remain prohibited from Git delivery.
