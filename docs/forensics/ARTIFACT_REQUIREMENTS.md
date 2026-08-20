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
