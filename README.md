# HiSPA Robotics v3.1

Fail-closed research implementation for the prospective HiSPA V5 robotics
mechanism pilot. Historical V4 outcomes remain immutable; V5 execution uses
separate stage authorization, public evidence, private custody and fresh-clone
audits.

The dedicated V5 route is implemented through C0, C1, C2, C3, D1, G0A, G0B,
G1, G2, G3 and G4. **Implementation does not imply authorization.** The current
execution release is still on hold.

The next permitted cloud action is the no-science release certification:

```text
notebooks/prospective/KAGGLE_V5_RELEASE_CERTIFICATION.ipynb
```

It must run in a fresh no-data Kaggle session and be independently approved
before C0. Real scientific execution remains prohibited until the corresponding
authorization and predecessor-custody gates are satisfied.

Before any V5 action, use the authoritative operator guide:

`docs/V5_PILOT_EXECUTION_GUIDE.md`

Portable repository checks:

```text
python -m hispa.cli.validate_repository
python -m pytest -q
git diff --check
git status --short
```
