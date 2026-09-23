# HiSPA Robotics v3.1

Fail-closed research implementation for the prospective HiSPA V5 robotics
mechanism pilot. Historical V4 outcomes remain immutable; V5 execution uses
separate stage authorization, public evidence, API-verified private custody and
fresh-clone audits.

The dedicated V5 route is implemented through C0, C1, C2, C3, D1, G0A, G0B,
G1, G2, G3 and G4. **Implementation does not imply authorization.**

## Current gate

Execution release is **on hold for final pre-release storage QA**.

The next permitted cloud action is the no-science storage/provisioning notebook:

```text
notebooks/prospective/KAGGLE_V5_STORAGE_CANARY.ipynb
```

It must verify recursive private Dataset upload/download at immutable version 1
and provision the two already-locked C1 input files. After independent review,
commit the generated C1 receipt as
`governance/v5/c1_input_dataset_receipt.json`, run full fresh-clone QA, and
freeze the source commit.

Only then run the no-data release certification. Current pre-release implementation status is recorded in `docs/reports/V5_PRE_RELEASE_IMPLEMENTATION_AUDIT_20260923.md`. C0 and all scientific stages
remain blocked by their exact authorization and predecessor-custody gates.

Read-only route status:

```text
python -m hispa.cli.v5_operator plan
```

Authoritative execution guide:

`docs/V5_PILOT_EXECUTION_GUIDE.md`

Portable repository checks:

```text
python -m hispa.cli.validate_repository
python -m pytest -q
ruff check src tests scripts --select F821,F822,F823
python scripts/generate_v5_execution_reset_notebooks.py
python scripts/generate_v5_release_certification_notebook.py
git diff --exit-code
git diff --check
git status --short
```
