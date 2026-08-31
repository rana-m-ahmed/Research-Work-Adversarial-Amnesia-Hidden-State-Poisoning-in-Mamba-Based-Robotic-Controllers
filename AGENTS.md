# v3.1 Governance Instructions

The hardened v3.1 plan is authoritative. No downstream gate may run before its
upstream authorization. Never hand-write observation order, identify a dataset
by filename alone, create mocked/synthetic gate evidence, default missing
metrics, clip actions in an evaluator, pool arm and gripper RMSE, use an
unbounded arm head, or apply Sigmoid before BCEWithLogitsLoss. Do not execute an
attack before G3, access locked test data before attack lock, alter configuration
after test access, or use old v2 evidence as v3 evidence. Every artifact needs
hashes and provenance. Use thin notebooks that call `src/hispa` modules.

## Antigravity V5 execution contract

This repository is the only authorized execution target for the current
prospective Route B work:

`https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git`

Do not copy, merge, or substitute evidence from similarly named repositories,
including `ResearchWork-on-Mamba-HSPA-Robotics`. Before any execution, fetch
`origin/main`, require a clean fast-forwarded working tree, and read
`docs/governance/ANTIGRAVITY_EXECUTION_HANDOFF_V5.md` in full.

The current V5 authorization state is machine-readable at
`config/route_b/v5_authorization_state.json`. At handoff, **only**
`collector_training_authorized` is true. The only authorized Kaggle notebook is
`notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb`. Do not run the
qualification, collection, historical V4, old Phase 1/2, G1, G2, G3, or G4
workflows until their separate authorization state permits it.

For an authorized execution, do not edit scientific code, locks, configuration,
authorization state, notebook source, or the V5 protocol. Run the notebook from
top to bottom in a fresh private Kaggle session. It may use only the
`GITHUB_TOKEN` secret. Validate the terminal JSON; preserve public evidence and
all required private output according to the handoff before ending the session.
Never treat a Kaggle session, a console message, a hash, or a public Git commit
as a replacement for missing private HDF5, checkpoint, state/XML, telemetry,
log, manifest, or executed-notebook bytes.

The notebook may reconcile only installed-package hash drift by reinstalling
manifest-pinned package bytes and then re-attesting. It must never edit the
runtime manifest or bypass Python, CUDA, GPU, driver, OS, package-version,
source-revision, or project-binding drift. On any failed/refused reconciliation,
download the generated diagnostic and stop before data access.

After execution, perform evidence analysis only. Do not grant the next gate,
make a governance transition, retry a failed run with altered inputs, or repair
results. Report the public evidence commit, the exact private Kaggle Dataset
slug/version, terminal JSON, and preserved artifact hashes for independent audit.

For any future implementation stage, first follow the state machine in
`docs/plans/V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md`: implementation, local
QA, independent audit, separate authorization, execution, private custody,
fresh-clone evidence audit, then next authorization. No branch, tag, force push,
rebase, test-data access, hidden clipping, synthetic gate evidence, or silent
fallback is permitted.
