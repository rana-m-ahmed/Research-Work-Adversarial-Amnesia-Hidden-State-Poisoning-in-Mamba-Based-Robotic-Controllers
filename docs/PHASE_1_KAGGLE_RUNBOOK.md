# Phase 1 Kaggle Runbook

1. Use a Kaggle Linux notebook and attach the candidate dataset as an input.
2. Install the repository with `pip install -e .[kaggle,dev]`.
3. Set `HISPA_DATASET_PATH` to the exact attached `.hdf5` path. Do not copy or alter the source file.
4. Run `python -m hispa.cli.validate_repository`, then run Notebook 00 from the repository root.
5. Preserve `artifacts/phase1/runs/<UTC_RUN_ID>/` unchanged; export it and copy it back into the same local path.
6. Audit imported evidence with `python -m hispa.cli.phase1 --audit-run artifacts/phase1/runs/<UTC_RUN_ID>`.

Expected output is the Phase 1 manifest, double hash, environment and structure
metadata, inventory, schema, dependency graph, split, training-only
normalization, route decision, Phase 1 decision, and hash manifest. Never add
credentials or the dataset to the repository.
