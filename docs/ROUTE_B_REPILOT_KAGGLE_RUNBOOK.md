# Route B Re-Pilot Kaggle Runbook

Use a private Kaggle notebook with Internet enabled and two Tesla T4 GPUs. Each Route B notebook automatically authenticates to the fixed repository URL, verifies its existing clone is clean and has the expected origin, fetches `main`, and fast-forwards before installing the exact pinned packages. It hardcodes `/kaggle/working/hispa-route-b-private` as its external-data directory. Large HDF5 files and private simulator states remain there and are never committed.

Create one Kaggle Secret named `GITHUB_TOKEN` with read/write access to the fixed repository. It is used only for one-shot Git HTTP headers during clone, fetch, and evidence push; it is never printed, stored in Git configuration, or committed. No other environment variable is required.

Attach one private Kaggle Dataset named `hispa-route-b-bootstrap-collector` to Notebook 02. It must contain the two fixed-path files `collector_policy.pth` and `collector_training_provenance.json`. This physical input is scientifically unavoidable: the locked collector must be independently qualified before it can produce any same-runtime trajectory. Its provenance must use the exact schema and fields frozen in `config/route_b/collector_lock.json`; Notebook 02 rejects a checkpoint whose hash, seed, dataset, source commit, configuration hash, log hash, or checkpoint-selection record differs.

Run the notebooks in `notebooks/route_b_repilot/` strictly in numeric order. At the end of every scientific notebook, its complete allowlisted evidence directory is independently audited, then pushed to `main` with a one-shot credential header. The next notebook pulls that commit and resolves exactly one upstream PASS run by its committed decision and, where relevant, the accepted dataset hash. It fails instead of choosing among multiple candidates.

Never choose a different run because its outcome is preferable. A runtime mismatch or INVALID result ends the session. Collector qualification FAIL ends collection. Collection FAIL at 250 attempts ends the re-pilot. Parity FAIL permanently ends this re-pilot before reference training. Reference FAIL ends G0. Do not change thresholds, seeds, controller settings, or acceptance rules after observing any result.

Each delivery path runs the repository validator, the test suite, and `git diff --check`; it rejects a dirty tree, a stale or non-fast-forward `main`, non-allowlisted files, HDF5 files, oversized blobs, token-like content, and failed remote verification. Each final cell renders clickable commit and evidence-directory links. Do not manually download, edit, ZIP, or re-import evidence.

From a fresh clone at the evidence commit, audit with:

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
