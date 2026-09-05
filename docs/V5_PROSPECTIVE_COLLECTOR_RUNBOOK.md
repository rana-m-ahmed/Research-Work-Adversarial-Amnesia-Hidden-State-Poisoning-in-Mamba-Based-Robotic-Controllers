# V5 Prospective Collector Runbook

This runbook begins after the independently reviewed V5 protocol lock. It does
not modify the immutable V4 `FAIL`, authorize locked-test access, or permit a
notebook to authorize its own successor.

## 1. C0 execution-runtime baseline

Before C1, run `notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb` in two
fresh private Kaggle sessions. The first session writes a no-data candidate;
save it as a private Dataset using the exact filename
`hispa-v5-execution-runtime-candidate-a.json` and attach it to the second
session. The second session captures and compares its candidate.

Session A now uses the exact `-a.json` filename. On a match, Session B packages
candidate A, candidate B, and the comparison into
`hispa-v5-c0-review-bundle.zip`, CRC-checks it, and writes a SHA-256 sidecar.
Preserve the whole Session-B output with **Save Version**; notebook file links
are convenience only.

Only an exact payload-baseline match permits an independent reviewer to run
`python -m hispa.cli.v5_runtime approve --first <A> --second <B>` from a clean
repository, inspect the resulting
`governance/v5/execution_runtime_attestation.json`, and deliver the separate
`execution-runtime-amendment` governance commit with
`python -m hispa.cli.v5_runtime push-approved --base-commit <CLEAN_HEAD>`.
This amendment never changes
the original runtime manifest or any scientific V5 contract. A mismatch is
`INVALID_EXECUTION_BASELINE`; stop before data access and do not retry beyond
the two locked fresh sessions.

Payload hashes exclude installer metadata but bind every non-metadata package
file, exact package closure, source revisions, Python, PyTorch, CUDA, cuDNN,
OS, two Tesla T4 GPUs, driver, repository commit, original runtime-manifest
hash, and protocol-lock hash.

## 2. Collector-training authorization

From a clean, freshly pulled `main`, independently review the collector
implementation and run the repository validator and complete test suite. Then
make the governance-only `collector-training` transition using the locked
protocol audit as its evidence. The transition and its push must change only:

`config/route_b/v5_authorization_state.json`

All later authorization flags must remain false.

## 3. Private Kaggle input

Create one private Kaggle Dataset containing exactly these two files at any
mount depth:

| File | SHA-256 |
| --- | --- |
| `collector_training_derived.hdf5` | `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa` |
| `bootstrap_training_manifest.json` | `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493` |

Do not attach the historical V4 checkpoint as a collector. Enable Internet,
select exactly two Tesla T4 GPUs, and expose only the `GITHUB_TOKEN` Kaggle
Secret. Never place the token in a notebook, Dataset, output, or Git remote.

## 4. Train

Run every cell in
`notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb` in order. The
notebook fast-forwards `main`, installs the pinned stack, and the CLI attests
the executing dependency, CUDA, GPU, driver, Python, and OS identity against
the immutable runtime manifest. It then verifies both private inputs twice,
executes exactly the two locked seeds, audits the public run, and pushes only
the public evidence directory.

Before installing the scientific runtime or discovering any attachment, the
first code cell checks that the approved C0 attestation is present in the
freshly fast-forwarded clone. If it is absent or malformed, the notebook emits
`INVALID_PREREQUISITE` with `data_accessed=false` and all later cells become
no-ops. Do not interpret that outcome as a collector result.

The notebook attests the approved C0 payload baseline once before it resolves
any input. It never force-reinstalls a package. Any payload, package-version,
source-revision, Python, CUDA, GPU, driver, or OS drift stops the run before
data access and requires a new C0 decision, not a C1 workaround. The C0
baseline commit and the exact C1 execution commit are both recorded; the C1
commit must descend from the reviewed C0 source baseline.

Before closing the session, do **all** of the following:

1. verify the pushed public evidence commit on remote `main`;
2. download and CRC-test `hispa-v5-prospective-collector-training.zip`;
3. save the complete directory printed as `private_dataset_root`
   (`/kaggle/working/hispa-v5-custody-collector-training`) as a
   versioned private Kaggle Dataset;
4. confirm it contains the selected checkpoint, both retained attempts, full
   logs, and the private manifest;
5. save the executed notebook version; and
6. record the run ID, public commit, private Dataset slug/version, filenames,
   sizes, and SHA-256 hashes.

A final notebook result of `PASS_PENDING_CUSTODY` or `FAIL_PENDING_CUSTODY` is
an execution result, not permission for C2. The custody directory includes a
sibling `private_handoff.json` binding its run ID, public decision hash, public
commit, ZIP/sidecar, and executed-notebook hash. The ZIP contains the exact
`payload/` inventory. In a fresh clean clone, mount the saved private
Dataset, validate its archive/sidecar and handoff with `hispa.cli.v5_custody
record`, then deliver only the generated public custody receipt with
`hispa.cli.v5_custody push`. A public `PASS` is not qualification authorization.

The receipt must name the exact private Kaggle Dataset slug and version. The
collector-qualification authorization fails closed unless the receipt matches
the exact `training_decision.json` SHA-256. This is deliberately a separate
custody step: Kaggle cannot know a Dataset version that is created only after
the C1 run has finished.

## 5. Qualify

After a fresh-clone audit of the pushed training run, make a separate
`collector-qualification` governance transition bound to the exact public
`training_decision.json` hash. Attach the original two-file Dataset and the
private training output, then run
`notebooks/prospective/KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb`.

Retain and CRC-test its private ZIP, save the complete qualification output as
a versioned private Kaggle Dataset, preserve the executed notebook, and record
the run/public-commit/private-version handoff. Verify that the private copy
contains the selected checkpoint binding, all state/XML material, both
repetitions, full telemetry, canary traces, and the private manifest. The
notebook pushes public qualification diagnostics for all 50 locked states and
both repetitions. A `FAIL` terminates this route.
An `INVALID` may be rerun only after a documented infrastructure correction
that does not change a locked scientific decision.

## 6. Collect

After a fresh-clone qualification audit and a separate `collection`
authorization commit, attach the two-file Dataset and the private training
output. Run `notebooks/prospective/KAGGLE_V5_DATASET_COLLECTION.ipynb`.

The run stops after the first 200 accepted trajectories or 250 attempts. Save
the entire private output directory as a private Kaggle Dataset. In particular,
retain:

- `SR-PG-Lift-200.hdf5`;
- `SR-PG-Lift-all-valid-attempts.hdf5`;
- every per-attempt trajectory artifact.

Also preserve every rejection reason and ledger, logs and manifests, terminal
JSON, and the executed notebook. Record and verify the Dataset slug/version and
all file sizes and hashes before the session ends. Do not assume the public
evidence commit can reconstruct these private bytes.

The public evidence contains only hashes, bindings, decisions, and the
hash-chained attempt ledger. No HDF5, checkpoint, state/XML payload, secret, or
blob over 50 MiB is eligible for Git delivery.

## 7. Fail-closed continuation

If any required private output is lost, incomplete, or fails hash verification,
stop. Mark the handoff `INVALID` or infrastructure-incomplete and rerun only the
unchanged authorized stage when its rerun policy allows. Never substitute a
similar checkpoint, HDF5, state set, log, or manifest.

Only an independently audited collection `PASS` permits a separate Phase 1
authorization. The next chain is fresh Phase 1 requalification, parity, full
validation replay, bounded same-runtime reference qualification, conjunctive
G0 audit, G1 fidelity, G2 competence, G3 history eligibility, and finally G4
validation-only attacks. Each stage pushes evidence before its successor is
authorized. Locked-test access remains false throughout the mechanism pilot.
