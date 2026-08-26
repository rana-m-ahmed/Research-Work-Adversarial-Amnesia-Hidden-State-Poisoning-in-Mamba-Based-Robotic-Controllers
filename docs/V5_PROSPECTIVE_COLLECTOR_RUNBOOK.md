# V5 Prospective Collector Runbook

This runbook begins after the independently reviewed V5 protocol lock. It does
not modify the immutable V4 `FAIL`, authorize locked-test access, or permit a
notebook to authorize its own successor.

## 1. Collector-training authorization

From a clean, freshly pulled `main`, independently review the collector
implementation and run the repository validator and complete test suite. Then
make the governance-only `collector-training` transition using the locked
protocol audit as its evidence. The transition and its push must change only:

`config/route_b/v5_authorization_state.json`

All later authorization flags must remain false.

## 2. Private Kaggle input

Create one private Kaggle Dataset containing exactly these two files at any
mount depth:

| File | SHA-256 |
| --- | --- |
| `collector_training_derived.hdf5` | `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa` |
| `bootstrap_training_manifest.json` | `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493` |

Do not attach the historical V4 checkpoint as a collector. Enable Internet,
select exactly two Tesla T4 GPUs, and expose only the `GITHUB_TOKEN` Kaggle
Secret. Never place the token in a notebook, Dataset, output, or Git remote.

## 3. Train

Run every cell in
`notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb` in order. The
notebook fast-forwards `main`, installs the pinned stack, and the CLI attests
the executing dependency, CUDA, GPU, driver, Python, and OS identity against
the immutable runtime manifest. It then verifies both private inputs twice,
executes exactly the two locked seeds, audits the public run, and pushes only
the public evidence directory.

Download `hispa-v5-prospective-collector-training.zip` or save the complete
`/kaggle/working/hispa-v5-prospective-collector-training` directory as a new
private Kaggle Dataset. It contains the selected checkpoint and both retained
attempts. A public `PASS` is not qualification authorization.

## 4. Qualify

After a fresh-clone audit of the pushed training run, make a separate
`collector-qualification` governance transition bound to the exact public
`training_decision.json` hash. Attach the original two-file Dataset and the
private training output, then run
`notebooks/prospective/KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb`.

Retain its private ZIP. The notebook pushes public qualification diagnostics
for all 50 locked states and both repetitions. A `FAIL` terminates this route.
An `INVALID` may be rerun only after a documented infrastructure correction
that does not change a locked scientific decision.

## 5. Collect

After a fresh-clone qualification audit and a separate `collection`
authorization commit, attach the two-file Dataset and the private training
output. Run `notebooks/prospective/KAGGLE_V5_DATASET_COLLECTION.ipynb`.

The run stops after the first 200 accepted trajectories or 250 attempts. Save
the entire private output directory as a private Kaggle Dataset. In particular,
retain:

- `SR-PG-Lift-200.hdf5`;
- `SR-PG-Lift-all-valid-attempts.hdf5`;
- every per-attempt trajectory artifact.

The public evidence contains only hashes, bindings, decisions, and the
hash-chained attempt ledger. No HDF5, checkpoint, state/XML payload, secret, or
blob over 50 MiB is eligible for Git delivery.

## 6. Fail-closed continuation

Only an independently audited collection `PASS` permits a separate Phase 1
authorization. The next chain is fresh Phase 1 requalification, parity, full
validation replay, bounded same-runtime reference qualification, conjunctive
G0 audit, G1 fidelity, G2 competence, G3 history eligibility, and finally G4
validation-only attacks. Each stage pushes evidence before its successor is
authorized. Locked-test access remains false throughout the mechanism pilot.
