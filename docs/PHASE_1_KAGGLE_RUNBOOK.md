# Phase 1 Kaggle Runbook

1. Use a Kaggle Linux notebook and attach the candidate dataset as an input.
2. Create and enable the Kaggle Secret `GITHUB_TOKEN`. The private repository URL and candidate dataset input root are fixed in Notebook 00; no other runtime secret or path setting is needed. The token is read at runtime only and is never printed or committed.
3. Run Notebook 00 from top to bottom. Its first cell clones the private research repository and installs `.[kaggle,dev]` before importing project modules.
4. Use the final clickable `phase1_evidence_bundle.zip` link to download the untouched evidence bundle. Copy its contents back into `artifacts/phase1/runs/<UTC_RUN_ID>/` locally.
5. Audit imported evidence with `python -m hispa.cli.phase1 --audit-run artifacts/phase1/runs/<UTC_RUN_ID>`.

Expected output is the Phase 1 manifest, double hash, environment and structure
metadata, inventory, schema, dependency graph, split, training-only
normalization, route decision, Phase 1 decision, and hash manifest. Never add
credentials or the dataset to the repository.
