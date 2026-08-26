# Kaggle Collector Forensics Execution Guide

Run the notebooks in order, using a **new clean Kaggle session for each notebook**. A prior notebook may optionally push only its completed forensic run; the next clean session then fast-forwards `main` before doing any work. Internet must be enabled for the repository clone and pinned package installation. F01 through F03, and any later authorized dynamic F04 ablation, must use the same locked Kaggle T4 x2 accelerator runtime as the failed v4 execution--even simulator-heavy F02/F03--because their commands attest the full runtime before producing evidence. F00, a correctly blocked F04 preflight, and F05 do not execute the dynamic policy or simulator. Use private notebooks because qualification states and large HDF5 artifacts are not public evidence.

## Required Kaggle datasets

1. `hispa-route-b-bootstrap-collector`: an extracted four-file bundle. For historical F03, all four files must hash-match the immutable v4 bundle. If the old log/provenance files were lost but `collector_policy.pth` and `frozen_bc_rnn_config.json` byte-match their locks, F00 recovery and F01/F02 may use the bundle only as `POLICY_CONFIG_COMPATIBLE_DIAGNOSTIC_ONLY`; that classification does not restore historical training provenance.
2. A private v4 qualification input containing `qualification_states.json` (SHA-256 `3e5d7813f537200cc753e8f346cae91fd5a7e2f53b8cfcb5654817b51b25181f`) and `determinism_canary.hdf5` (SHA-256 `7fb96b9011524909a3b56266d87028c8ba3564efef61715155031fc992ac188f`).
3. A private hybrid-data input containing `collector_training_derived.hdf5`, `bootstrap_training_manifest.json`, and the original legacy `low_dim.hdf5` (SHA-256 `18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74`). The manifest supplies and authenticates the derived HDF5 hash.

Candidate F03 may encounter recorded XML that names assets removed from the pinned runtime (for example, Panda `link0_vis.stl` or the Rethink-mount `pedestal.stl`). Before simulator replay, the command scans exactly the 30 selected validation XMLs. It resolves only missing `.stl` or `.obj` files under the committed RobotSuite asset-policy prefixes, from the immutable v1.3 source commit; prelocked assets use committed SHA-256 values and newly discovered selected-XML assets are read twice and must hash identically. The temporary cache never changes Robosuite 1.5.1, either HDF5 input, or XML on disk. The complete resolution ledger is evidence, so Kaggle Internet must remain enabled for F03.

The command then tests the selected XMLs' model-graph restore compatibility before replay. If every one has the known legacy/current geometry-name incompatibility (for example, old `robot0_g0_vis` versus the pinned runtime's `robot0_link0_visual`), F03 records that incompatibility and performs only a clearly labelled **current-runtime state-only diagnostic**. It does not load the incompatible XML during transitions and never treats this as recorded-XML parity or a G0 result. Mixed or any other restore failure is `INVALID`.
4. The original tracked qualification JSON/CSV comes from the repository clone; do not upload edited copies.

The notebooks resolve files recursively, require one exact match, reject symlinks and ambiguity, and validate hashes before execution.

## Recovery-only path for lost v4 diagnostic inputs

Do **not** rerun the historical collector-qualification notebook, and do not run a new collector qualification, if the original private `qualification_states.json` and `determinism_canary.hdf5` were not retained. That would be a different scientific run and cannot repair the immutable historical record.

Instead, pull the current repository in a **fresh private Kaggle T4 x2 session**, run F00 through its normal preflight, set `RECOVER_LOST_V4_DIAGNOSTIC_INPUTS = True` in F00's optional recovery cell, and run that cell. It accepts either the exact historical bundle or a clearly labelled diagnostic-only bundle whose policy checkpoint and frozen configuration byte-match the immutable locks. It invokes only `recover-v4-inputs`: it loads the locked checkpoint solely to recover its machine-generated observation keys, attests every locked simulator/runtime and controller field, reconstructs the 50 deterministic reset states and 64 fixed canary transitions, and executes neither policy actions nor qualification rollouts. If Kaggle's unrelated ambient package inventory changed, the full-capture drift is recorded explicitly and cannot support a scientific parity claim.

The command fails closed unless the reconstructed files byte-match both immutable historical hashes. On success it writes `hispa-v4-diagnostic-inputs.zip` under `/kaggle/working`. Download it using Kaggle's Output pane and create a **private** Kaggle Dataset containing the extracted three files. Do not push the archive, state JSON, or HDF5 canary to GitHub. Attach that private Dataset to F01 and F02.

## Notebook order and hard stops

1. `KAGGLE_F00_FORENSIC_PREFLIGHT.ipynb`: stop on source/hash/authorization failure or missing inputs.
2. `KAGGLE_F01_STATIC_AND_INFERENCE_FORENSICS.ipynb`: stop unless the dynamic checkpoint class, complete CPU/GPU ladder, and content-addressed timestep telemetry are captured.
3. `KAGGLE_F02_SIMULATOR_FIRST_DIVERGENCE.ipynb`: stop on canary/state mismatch, missing paired closed-loop coverage, or incomplete restoration evidence.
4. `KAGGLE_F03_HYBRID_DATASET_AND_LOSS_AUDIT.ipynb`: stop on dataset ambiguity/hash mismatch, incomplete legacy-transition coverage, or failure to dynamically reconstruct the retained checkpoint loss.
5. `KAGGLE_F04_MITIGATION_ABLATIONS.ipynb`: do not execute conditions whose causal prerequisites are unmet; all outputs remain non-scientific.
6. `KAGGLE_F05_FORENSIC_ADJUDICATION.ipynb`: attach a reviewed `root_cause_hypotheses.json`; select no collector unless all eight hypotheses are evidence-complete, the hybrid mismatch is classified, and the six-field causal statement is complete.

The adjudication input uses exactly the eight snake-case hypothesis keys in the root-cause template, values only from `CONFIRMED`, `PARTIALLY_SUPPORTED`, `UNRESOLVED`, and `NOT_TESTED`, a `hybrid_mismatch` of `SMALL`, `SUBSTANTIAL`, or `UNRESOLVED`, an optional Boolean `scripted_expert_feasible`, and `causal_statement` fields `root_cause`, `invalid_action_subtype`, `repeat_instability`, `mitigation`, `residual_risks`, and `new_protocol_implication`.

## Secrets and optional delivery

`GITHUB_TOKEN` is the only secret. It is read only for an authenticated clone/pull or a push, passed using a one-shot HTTP header, never printed or persisted. F01 and F02 explicitly enable their forensic-only delivery after a completed run; all other notebooks keep delivery off by default unless `ALLOW_FORENSIC_PUSH=1` is set. F01 is hard-bound to an `inference-forensics` run and F02 to a `simulator-forensics` run, so a stale `RUN_DIRECTORY` cannot be delivered. Delivery validates the ledger, accepts only the completed forensic run allowlist, rejects HDF5/private artifacts and oversized blobs, requires the recorded `main` commit to remain current, and verifies the remote commit after a fast-forward push.

Notebook completion is not a scientific gate result. These notebooks cannot modify the v4 FAIL, enable Notebook 03, authorize collection, or access locked-test data.

## Candidate recovery sequence after completed F01/F02

Do not run historical F03 with regenerated log or provenance files. Use the separately named recovery notebooks in fresh sessions:

1. `KAGGLE_CF03_CANDIDATE_HYBRID_AUDIT.ipynb` with the exact four-file candidate collector Dataset and `hispa-route-b-hybrid-inputs`. It validates the tracked candidate-cohort lock, uses only bootstrap training IDs for action support and descriptive observation shift, and uses exactly the 30 bootstrap validation IDs for three-replica transition and dynamic loss reconstruction. It never reads a test-valued mask.
2. `KAGGLE_CF04_CAUSAL_ABLATIONS.ipynb` with the candidate collector Dataset and recovered `qualification_states.json`. It executes the four stepped conditions and the never-stepped clipping counterfactual over 50 states, two repetitions, and horizon 400.
3. `KAGGLE_CF05_REVISION_ADJUDICATION.ipynb` after both prior evidence commits have reached `main`. It needs no GPU or private Dataset. It validates the F01, F02, candidate F03, and F04 ledgers before producing the revised non-authorizing decision.

The three recovery notebooks auto-pull `main`, accept only `GITHUB_TOKEN`, and push only their own ledger-validated forensic run. Candidate F03 `INVALID` or an incomplete F04/F05 is a hard stop. A complete F05 still requires an independent all-`VERIFIED` review before `python -m hispa.cli.v5_protocol audit-lock` can return `READY_FOR_PROSPECTIVE_LOCK`.

The lock audit additionally requires a machine-generated prospective runtime manifest containing the pinned Robosuite and Robomimic commits, MuJoCo 3.2.3, exact Python/PyTorch/CUDA/GPU/OS identities, the complete package inventory and package hashes, and a canonical `runtime_hash`. Every later permitted authorization (`collector-training`, `collector-qualification`, `collection`, `phase1`, `parity`, `reference`, `g0`, `mamba-training`, `history`, and `attack-validation`) is a distinct clean-base governance transition with independently validated evidence. The retained `test_access_authorized` field stays false.

After a route-eligible revised F05 and an all-`VERIFIED` independent review, run `notebooks/prospective/KAGGLE_V5_PROTOCOL_LOCK.ipynb` in a fresh private Kaggle **T4 x2 GPU** session with Internet enabled. Attach no Dataset. `GITHUB_TOKEN` is its only secret or external input. The notebook auto-pulls `main`, installs the exact pinned simulator sources, and executes the equivalent production commands:

```text
python -m hispa.cli.v5_protocol capture-runtime --output governance/v5/runtime_manifest.json
python -m hispa.cli.v5_protocol audit-lock --f05-run diagnostics/collector_forensics/runs/20260826T124813Z --runtime-manifest governance/v5/runtime_manifest.json
python -m hispa.cli.v5_protocol authorize protocol-lock --evidence governance/v5/protocol_lock_audit.json --f05-run diagnostics/collector_forensics/runs/20260826T124813Z --runtime-manifest governance/v5/runtime_manifest.json
```

The runtime manifest is committed first. The `authorize protocol-lock` command then creates the lock audit and authorization-state change atomically from that same clean commit; never create or commit the tracked audit separately. If a session stops after the runtime commit, rerun the notebook from a fresh session: it validates and resumes from that exact committed manifest. The notebook stages only the two exact governance allowlists, rejects unrelated changes and secrets, refuses a moved remote `main`, performs no force push or rebase, and verifies both remote commits. Its final links open the runtime manifest, lock audit, authorization state, and commits. Stop after it succeeds: collector training still requires a separate audited `collector-training` authorization transition. `test-access` is intentionally rejected even after G4; a separately reviewed confirmatory protocol is required.
