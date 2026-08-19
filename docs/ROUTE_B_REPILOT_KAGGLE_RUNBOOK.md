# Route B Re-Pilot Kaggle Runbook

Use a private Kaggle notebook with Internet enabled and two Tesla T4 GPUs. Clone the repository at the reviewed commit, install the exact packages and source commits in `config/route_b/runtime_lock.json`, and restart the kernel before scientific work. Set `HISPA_ROUTE_B_DATA_ROOT` to a persistent Kaggle working directory. Large HDF5 files and private simulator states remain there and must not be committed.

The bootstrap collector checkpoint must be supplied through `HISPA_COLLECTOR_CHECKPOINT`, and its strict provenance JSON through `HISPA_COLLECTOR_TRAINING_PROVENANCE`. It may originate from the legacy corpus, but its only authorized role is collection. The provenance must use the schema and exact fields frozen in `config/route_b/collector_lock.json`; Notebook 02 rejects a checkpoint whose hash, seed, dataset, source commit, configuration hash, log hash, or checkpoint-selection record does not match.

Run the notebooks in `notebooks/route_b_repilot/` strictly in numeric order. After each successful notebook, set the next notebook's input variables to the exact output directories:

- `HISPA_COLLECTOR_RUN`
- `HISPA_COLLECTION_RUN`
- `HISPA_PHASE1_RUN`
- `HISPA_PARITY_RUN`
- `HISPA_REFERENCE_RUN`

Never choose a different run because its outcome is preferable. A runtime mismatch or INVALID result ends the session. Collector qualification FAIL ends collection. Collection FAIL at 250 attempts ends the re-pilot. Parity FAIL permanently ends this re-pilot before reference training. Reference FAIL ends G0. Do not change thresholds, seeds, controller settings, or acceptance rules after observing any result.

For each run, export only the ignored evidence directory plus the external-data hash manifests. Preserve paths and file bytes. Do not edit JSON, CSV, HDF5, or hash ledgers. From a fresh clone at the evidence commit, audit with:

```bash
python -m hispa.cli.audit_collection <COLLECTION_RUN> --external-data-root <DATA_ROOT>
python -m hispa.cli.audit_phase1 <PHASE1_RUN>
python -m hispa.cli.audit_parity <PARITY_RUN>
python -m hispa.cli.audit_reference <REFERENCE_RUN> --external-data-root <DATA_ROOT>
python -m hispa.cli.audit_g0 \
  --collector-run <COLLECTOR_RUN> \
  --collection-run <COLLECTION_RUN> \
  --external-data-root <DATA_ROOT> \
  --phase1-run <PHASE1_RUN> \
  --parity-run <PARITY_RUN> \
  --reference-run <REFERENCE_RUN>
```

Before every evidence commit, run `python -m hispa.cli.validate_repository`, `pytest -q`, and `git diff --check`. Force-pushes, branches, tags, HDF5 commits, token persistence, and post-hoc artifact edits are prohibited.
