# Phase 2 Kaggle Runbook

> **Historical workflow notice:** Do not run these pre-V5 parity/reference
> instructions as the active prospective workflow. Follow
> `docs/plans/V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md`; new-dataset parity and
> reference execution require dedicated V5 implementation, QA, authorization,
> and private-output custody first.

Phase 2 uses two clean Kaggle sessions. Notebook 01 produces and pushes Route B derivation and parity evidence. Notebook 02 starts from that pushed commit, regenerates the derived dataset, trains the reference policy, audits G0, and pushes final evidence. Neither notebook changes governance flags.

## Kaggle settings

- Accelerator: use the same Kaggle GPU type for both notebooks; the complete runtime, CUDA, driver, and GPU manifest must match.
- Internet: enabled for the pinned source download and Git operations.
- Secret: enable `GITHUB_TOKEN` with read/write access to the configured private repository. The token is passed only in a one-shot Git HTTP header and is never persisted.
- Do not attach the prohibited 53-D `low_dim_v15.hdf5` dataset.

## Notebook 01 — Route B and parity

1. Open `notebooks/01_environment_transition_and_replay.ipynb` in a fresh Kaggle session.
2. Run every cell in order without editing constants.
3. The notebook clones `main`, installs Robosuite and Robomimic from the locked commits plus MuJoCo 3.2.3, and streams the official raw corpus if `HISPA_ROUTE_B_RAW_PATH` is not supplied.
4. It double-hashes the source, derives the schema-driven 55-D dataset twice, reruns Phase 1, performs real transition/full-replay qualification on the 30 validation trajectories, and pushes two fast-forward-only commits.
5. Preserve the printed Phase 2 run ID. Use the final clickable links to verify the commits and evidence directory on GitHub.

Expected commits are:

```text
evidence(phase1): lock Route B v1.5.1-derived dataset <PHASE1_RUN_ID>
evidence(phase2): record runtime parity <PHASE2_RUN_ID>
```

Any source hash, runtime lock, 55-D schema, deterministic derivation, transition coverage, replay, provenance, or Git synchronization failure is terminal. HDF5 files are cache-only and are never staged.

## Notebook 02 — reference and G0

1. Start a fresh Kaggle session after Notebook 01's remote commit is visible.
2. Open `notebooks/02_reference_policy_qualification.ipynb` and run every cell in order.
3. If more than one parity-PASS evidence directory exists, set `HISPA_PHASE2_RUN_ID` to the preserved run ID before the selection cell.
4. The notebook regenerates and hash-checks the derived dataset, generates the upstream Robomimic v0.4.0 BC-RNN recipe, applies only audited overrides, trains on the `train` mask, selects by validation loss from the `valid` mask, and evaluates the same 50 independently seeded states twice.
5. Follow the clickable commit and evidence-directory links. A final PASS is evidence for an independent governance audit; it does not itself change authorization flags.

Expected final commit:

```text
evidence(phase2): finalize G0 <PASS|FAIL> <PHASE2_RUN_ID>
```

If the inference checkpoint exceeds 50 MiB, the run stops as infrastructure-incomplete. Do not introduce Git LFS, Releases, manual ZIP transfer, force pushes, rebases, branches, or tags.

## Fresh-clone verification

After the final push, clone `main` into a clean directory and run:

```bash
python -m pip install -e '.[kaggle,dev]'
python -m hispa.cli.validate_repository
python -m hispa.cli.phase2 audit-run artifacts/phase2/runs/<PHASE2_RUN_ID>
pytest -q
git diff --check
git status --short
```

Only an independently audited G0 PASS permits a separate governance commit setting `g0_authorized` and `g1_authorized` true. Training, history, attack-validation, and test-access authorization remain false.
