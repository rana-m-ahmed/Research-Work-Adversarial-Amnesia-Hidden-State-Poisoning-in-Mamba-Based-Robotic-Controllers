# V5 Prospective Collector Runbook

This runbook begins after the independently reviewed V5 protocol lock. It does
not modify the immutable V4 `FAIL`, authorize locked-test access, or permit a
notebook to authorize its own successor.

The authoritative end-to-end execution guide is
`docs/V5_PILOT_EXECUTION_GUIDE.md`. This collector runbook describes the
C0-C3 subset only.

## 1. Pre-release storage gate

Before source freeze, run
`notebooks/prospective/KAGGLE_V5_STORAGE_CANARY.ipynb` in a fresh no-science
Kaggle session.

Enable:

- `GITHUB_TOKEN` for private repository read access;
- `KAGGLE_API_TOKEN` for Dataset API operations;
- `HISPA_KAGGLE_OWNER` containing the exact Kaggle owner slug.

The canary must verify recursive nested upload/download, immutable version 1,
byte-for-byte SHA-256 equality, and the no-blind-retry path. If provisioning the
C1 inputs in the same session, the generated receipt must be independently
reviewed, including confirming the Dataset is private in Kaggle, and then
committed unchanged as:

`governance/v5/c1_input_dataset_receipt.json`

The C1 input Dataset must contain exactly:

| File | SHA-256 |
| --- | --- |
| `collector_training_derived.hdf5` | `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa` |
| `bootstrap_training_manifest.json` | `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493` |

Do not add a historical V4 checkpoint or any extra file to this Dataset.

## 2. C0 execution-runtime baseline

After release certification is independently approved, run
`notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb` in two fresh,
no-science Kaggle sessions.

Session A captures
`hispa-v5-execution-runtime-candidate-a.json` first. Only after the runtime
measurement is complete does the notebook use the Kaggle storage credentials
to API-create and independently verify an immutable private version-1 handoff
Dataset. If storage finalization fails after capture, the runtime measurement
remains valid: preserve the candidate and retry storage only. Do not recapture
the runtime merely because the storage API failed.

Attach exactly the verified Session-A Dataset/version to fresh Session B.
Session B captures candidate B and requires exact payload-baseline equality.
On a match it creates and CRC-tests:

- candidate A;
- candidate B;
- the comparison record;
- `hispa-v5-c0-review-bundle.zip`;
- its SHA-256 sidecar.

The review custody is then API-created and independently byte-verified. A
storage failure after a valid A/B comparison does not invalidate that
comparison; retry storage only.

The notebook emits `storage_stage` and `storage_run_id` in
`HISPA_C0_STORAGE_JSON`. Reuse that exact run ID during recovery. For
Session A:

`python -m hispa.cli.v5_kaggle finalize-c0-a --root <repo> --candidate <candidate-a.json> --run-id <storage_run_id> --receipt <receipt.json>`

For Session B review storage:

`python -m hispa.cli.v5_kaggle finalize-c0-review --root <repo> --bundle <review-bundle.zip> --sidecar <review-bundle.zip.sha256> --run-id <storage_run_id> --receipt <receipt.json>`

These are no-science transport recovery commands. They revalidate preserved
bytes and must not recapture either runtime candidate.

Only an exact payload-baseline match permits an independent reviewer to run
`python -m hispa.cli.v5_runtime approve --first <A> --second <B>` from a clean
repository and deliver the separate execution-runtime amendment.

A mismatch is `INVALID_EXECUTION_BASELINE`. Stop before scientific data
access.

## 3. Collector-training authorization and input

From a clean freshly pulled `main`, require the reviewed execution-runtime
attestation and the committed
`governance/v5/c1_input_dataset_receipt.json`.

Before C1 starts, `python -m hispa.cli.qa_v5 --stage c1` must pass. The QA
command validates:

- exact collector-training authorization;
- successor authorization still false;
- locked-test access false;
- reviewed execution-runtime attestation;
- exact two-file C1 Dataset receipt;
- local HEAD == `origin/main`;
- clean working tree;
- declared tests and repository validation.

Run
`notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb` with only the
scientific input Dataset attached and `GITHUB_TOKEN` enabled. The scientific
notebook does not need Kaggle storage credentials.

Before scanning `/kaggle/input`, it validates the committed C1 input Dataset
receipt. It then double-hash verifies the two mounted inputs, attests the exact
approved runtime, checks the authorization state, and executes exactly the two
locked collector seeds.

## 4. C1 private preservation and custody

The scientific notebook preserves private bytes before Git delivery can fail.
The custody payload must retain both retained attempts, the selected checkpoint,
full logs, manifests, and all required private state.

The notebook packages and CRC-tests
`hispa-v5-prospective-collector-training.zip` and emits
`PASS_PENDING_CUSTODY` or `FAIL_PENDING_CUSTODY` for a valid scientific
result. A Git delivery failure must not trigger a science rerun.

After the Kaggle execution has finished:

1. preserve the complete scientific custody root;
2. export the final untouched executed notebook and independently calculate its
   SHA-256;
3. run `notebooks/prospective/KAGGLE_V5_CUSTODY_COMPLETION.ipynb` in a fresh
   no-science session;
4. supply only the stage, run ID, saved custody root, final notebook path, and
   final notebook hash;
5. let the notebook derive the public evidence commit from the tracked decision;
6. let it API-create or recover the deterministic private Dataset;
7. require immutable version 1 and independently re-download/hash every byte;
8. generate `kaggle_dataset_receipt.json` and `custody_receipt.json`;
9. audit both receipts and the complete mounted private Dataset;
10. push only those two small public custody receipts.

Dataset slug/version is never operator-typed. The verified Dataset receipt is
the source of that identity.

No successor is authorized by custody completion.

## 5. Qualify

After C1 `PASS`, public evidence delivery, private custody, fresh-clone audit,
and the separate collector-qualification authorization transition, run
`notebooks/prospective/KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb`.

Attach the exact receipt-bound private C1 Dataset and the original locked C1
input Dataset. The notebook must validate the private handoff and selected
checkpoint before simulator construction.

C2 requires at least 45/50 successes twice, identical labels/canary traces,
exact-sign gripper actions, bounded arm actions, and zero clipping, invalid
actions, numerical failures, or historical V4-state overlap.

Preserve all private state/XML material, both repetitions, telemetry, canary
traces, manifests and logs. Finalize C2 using the same no-science
`KAGGLE_V5_CUSTODY_COMPLETION.ipynb` workflow. Do not manually create a
Dataset version or type a Dataset slug/version.

A valid C2 `FAIL` terminates this collector route. An `INVALID` may be rerun
only after a documented infrastructure correction that leaves the scientific
contract unchanged.

## 6. Collect

After an audited C2 `PASS` and separate collection authorization, run
`notebooks/prospective/KAGGLE_V5_DATASET_COLLECTION.ipynb`.

Attach the exact receipt-bound C1 and C2 private Datasets plus the original
locked C1 input Dataset. The run accepts the first 200 structurally valid
successes and attempts at most 250 trajectories.

The private payload must retain:

- `SR-PG-Lift-200.hdf5`;
- `SR-PG-Lift-all-valid-attempts.hdf5`;
- every per-attempt trajectory artifact;
- all rejection reasons and ledgers;
- logs, manifests, terminal records, state/XML material and required telemetry.

Finalize C3 through the same API-backed custody completion workflow. The
canonical private Dataset is immutable version 1 and is independently
re-downloaded and byte-verified before the public custody receipts can be
pushed.

The public evidence contains only hashes, bindings, decisions and small
diagnostics. No HDF5, checkpoint, raw state/XML payload, private tensor archive,
secret or oversized blob is eligible for Git delivery.

## 7. Fail-closed continuation

If required private output is lost, incomplete or fails byte verification,
stop. Preserve the valid scientific result when possible and repair only the
failed transport/custody layer. Do not rerun science for a Git push failure,
Dataset upload failure, lost API acknowledgement, or missing final notebook
export when the scientific payload has already completed.

If scientific execution itself was interrupted before a terminal result, mark
that attempt infrastructure-invalid and rerun only the exact unchanged stage
when governance permits.

Never substitute a similar checkpoint, HDF5, state set, log, Dataset version or
manifest.

Only an independently audited C3 `PASS` permits a separate Phase 1
authorization. Locked-test access remains false throughout the mechanism pilot.
