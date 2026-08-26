# Prospective Cohort Draft Handoff

The current private 01a rerun is a new prospective candidate cohort. It is not a recovery of the immutable Route B v4 collector bundle, and it must never be attached to or accepted by historical F00--F05.

The non-scientific intake command records the new input hashes and verifies their internal training provenance without authorizing training, qualification, collection, G0, or test access:

```text
python -m hispa.cli.prospective_cohort intake \
  --collector-bundle <EXTRACTED_FOUR_FILE_BUNDLE> \
  --derived-hdf5 <collector_training_derived.hdf5> \
  --bootstrap-manifest <bootstrap_training_manifest.json> \
  --legacy-hdf5 <low_dim.hdf5> \
  --output-directory /kaggle/working/hispa-v5-draft-candidate-intake
```

The self-contained Kaggle entry point is `notebooks/prospective/KAGGLE_V5_DRAFT_COHORT_INTAKE.ipynb`. Attach only the new four-file collector Dataset and the new hybrid-input Dataset. It pulls the repository with `GITHUB_TOKEN`, has no evidence-delivery path, and writes metadata only under `/kaggle/working/hispa-v5-draft-candidate-intake`.

Run it only in a clean private Kaggle T4 x2 session with the two private candidate datasets attached. The output directory is metadata only, remains outside Git, and should be retained through the saved Kaggle-version Output panel.

`DRAFT_INTAKE_COMPLETE_UNAUTHORIZED` means the candidate files are internally consistent. It does not mean that the historical v4 forensic result was recreated, that F01/F02 may run on this bundle, that root cause is complete, or that any scientific activity is authorized.

The governance-only review audit may be run locally against the retained intake metadata. Before approval it returns exit code `2` and `NOT_READY_FOR_LOCK` while an independent-review prerequisite remains unresolved:

```text
python -m hispa.cli.v5_review audit --intake-json <prospective_cohort_intake.json>
```

The independent review is now `APPROVE_FOR_PROSPECTIVE_LOCK`. The next and only permitted execution is `notebooks/prospective/KAGGLE_V5_PROTOCOL_LOCK.ipynb` in a fresh private Kaggle T4 x2 session with Internet and `GITHUB_TOKEN`, and with no Dataset attached. It captures and commits the prospective runtime, then atomically records the hash-bound lock audit and protocol-lock authorization. It does not authorize collector training, qualification, collection, G0, or test access. A separate audited `collector-training` governance commit is required afterward.
