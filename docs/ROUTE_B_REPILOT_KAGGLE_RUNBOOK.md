# Route B Re-Pilot Kaggle Runbook

> **Immutable V4 historical workflow:** This runbook belongs to the failed V4
> re-pilot and must not be used to execute V5. The active path is
> `docs/plans/V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md`.

Use a private Kaggle notebook with Internet enabled and two Tesla T4 GPUs. Each Route B notebook automatically authenticates to the fixed repository URL, verifies its existing clone is clean and has the expected origin, fetches `main`, and fast-forwards before installing the exact pinned packages. It hardcodes `/kaggle/working/hispa-route-b-private` as its external-data directory. Large HDF5 files and private simulator states remain there and are never committed.

Create one Kaggle Secret named `GITHUB_TOKEN` with read/write access to the fixed repository. It is used only for one-shot Git HTTP headers during clone, fetch, and evidence push; it is never printed, stored in Git configuration, or committed. No other environment variable is required.

Run `01a_train_bootstrap_collector.ipynb` after Notebook 01 and before Notebook 02. With Internet enabled, it streams the fixed official raw `demo_v15.hdf5` corpus from the pinned public source, hashes it twice, and refuses anything that differs from the locked identity. It never uses an attached old HDF5 or the prohibited 53-D low-dimensional artifact. It then derives a private, bootstrap-only 55-D training view, trains the locked BC-RNN, selects the earliest minimum complete-trajectory validation-loss checkpoint, and creates an output directory. It does not create scientific evidence or authorize collection.

Save the completed Notebook 01a version and create a private Kaggle Dataset named `hispa-route-b-bootstrap-collector` from that unchanged output directory. Attach it to Notebook 02. It must contain exactly these retained inputs: `collector_policy.pth`, `collector_training_provenance.json`, `frozen_bc_rnn_config.json`, and `collector_training.log`. This physical handoff is necessary because the checkpoint is prohibited from Git. Notebook 02 rejects a bundle whose checkpoint, seed, raw-corpus identity, source commit, frozen configuration, training log, or checkpoint-selection record does not validate.

Notebook 02 resolves exactly one four-file bundle across Kaggle's short mount layout, the newer `/kaggle/input/datasets/<owner>/<slug>` layout, and the prior Notebook 01a working directory when the same interactive session is retained. It rejects zero or multiple candidates and rejects missing, extra, nested, symlinked, or non-file bundle entries. A committed Kaggle run still requires the private Dataset to be attached because another notebook's `/kaggle/working` directory is not automatically mounted. Its evidence retains the complete runtime and controller attestations, recomputes every private initial-state and model-XML hash, binds both rollout repetitions to those identities, strictly parses recorded booleans, recomputes the qualification metrics, and permits Notebook 03 only after the committed decision is `PASS`.

If Notebook 01a reaches a `PASS` collector result but its orchestration cell is interrupted afterward, keep that Kaggle session. Rerun the updated Notebook 01a: it recognizes only the exact four-file bundle above, revalidates every retained hash and the checkpoint's 55-D loader metadata with the `audit` command, and proceeds without retraining. An incomplete bundle or any extra output entry remains a hard stop.

Notebook 01a creates two separate verified ZIPs in `/kaggle/working`. `hispa-route-b-bootstrap-collector.zip` contains exactly the four collector-bundle files, for Notebook 02. `hispa-route-b-bootstrap-training-artifacts.zip` contains exactly `collector_training_derived.hdf5` and `bootstrap_training_manifest.json`; its derived-HDF5 hash must agree with the manifest before it is written. Save the executed Kaggle notebook version and retain both ZIPs from that version’s **Output** panel. Do not rely on a live-session `/kaggle/working` file link: Kaggle may return 404 even when the output file exists. Extract each ZIP unchanged when creating private Kaggle Datasets: the four collector files must remain alone at the root of `hispa-route-b-bootstrap-collector`, while the training-artifact pair remains separate for F03. Do not put the two training artifacts into the collector Dataset.

Run the notebooks in `notebooks/route_b_repilot/` strictly in numeric order, including `01a` between 01 and 02. Every scientific notebook independently audits and pushes its complete allowlisted evidence directory to `main` with a one-shot credential header. The bootstrap checkpoint is an explicit exception: it stays private in Kaggle and is never pushed to GitHub. The next notebook pulls `main` and resolves exactly one upstream PASS run by its committed decision and, where relevant, the accepted dataset hash. It fails instead of choosing among multiple candidates.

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
