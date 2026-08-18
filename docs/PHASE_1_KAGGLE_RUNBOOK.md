# Phase 1 Kaggle Runbook

1. Use a Kaggle Linux notebook and attach the candidate dataset as an input.
2. Create Kaggle Secrets named `HISPA_REPOSITORY_URL` (the clean v3.1 GitHub repository) and, optionally, `GITHUB_TOKEN`. The token is read at runtime only and is never printed or committed.
3. Set `HISPA_DATASET_INPUT_ROOT` to the attached Kaggle input directory. Notebook 00 discovers exactly one HDF5 file beneath it and sets `HISPA_DATASET_PATH` only for that run.
4. Run Notebook 00 from top to bottom. Its first cell clones the repository and installs `.[kaggle,dev]` before importing project modules.
5. Use the final clickable `phase1_evidence_bundle.zip` link to download the untouched evidence bundle. Copy its contents back into `artifacts/phase1/runs/<UTC_RUN_ID>/` locally.
6. Audit imported evidence with `python -m hispa.cli.phase1 --audit-run artifacts/phase1/runs/<UTC_RUN_ID>`.

Expected output is the Phase 1 manifest, double hash, environment and structure
metadata, inventory, schema, dependency graph, split, training-only
normalization, route decision, Phase 1 decision, and hash manifest. Never add
credentials or the dataset to the repository.
