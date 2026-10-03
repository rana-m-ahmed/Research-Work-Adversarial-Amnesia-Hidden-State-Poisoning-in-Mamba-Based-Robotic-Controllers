# HiSPA V5 Agent Instructions

## Active Repository

- Use only `D:\research-work\hispa-robotics-v3` and its configured `origin/main`.
- Never import code or evidence from `ResearchWork-on-Mamba-HSPA-Robotics`.
- Read `docs/governance/ANTIGRAVITY_EXECUTION_HANDOFF_V5.md` before V5 work.
- Use `docs/V5_PILOT_EXECUTION_GUIDE.md` as the single operator checklist.
- Treat V4 evidence and the locked V5 scientific contracts as immutable.

## Antigravity V5 execution contract

- Current authorization is in `config/route_b/v5_authorization_state.json`; only `collector_training_authorized` is true.
- Before source freeze, pass the no-science storage canary, independently review/commit the exact C1 input Dataset receipt, and pass the portable pre-release audit.
- Before C0, run the no-science release certification in a fresh no-data Kaggle session and obtain the tracked `governance/v5/release_certification_attestation.json` approval commit.
- C0 runtime baseline is non-scientific; C1 is the only currently authorized scientific stage after the release certification and C0 amendments are approved.
- The current C1 entry point is `notebooks/prospective/KAGGLE_V5_MANAGED_COLLECTOR_TRAINING.ipynb`, which executes the canonical `KAGGLE_V5_COLLECTOR_TRAINING.ipynb` in the managed interpreter.
- Do not run C2/C3/D1/G0/G1/G2/G3/G4, old Route B notebooks, or test-split work until separately authorized.
- D1-G4 dedicated V5 workflows are implemented, but remain unauthorized until their predecessor evidence, custody, fresh-clone audit and separate authorization transition are complete.
- C3 authorization is blocked unless `qa_v5` continues to report the complete D1-G4 route implementation-ready.
- A valid `FAIL` is a final bounded outcome; never retry for a better result or alter a scientific lock after observing it.
- Do not grant the next gate; only a fresh-clone evidence audit and separate governance commit may do so.

## Runtime and Evidence

- On current Python 3.13 Kaggle images use the managed launchers, which run the canonical tracked notebooks inside isolated Python 3.12.13. Do not ask the operator to recover an unavailable older image. Full setup logs and the dependency plan stay outside Git; fresh release certification and two C0 captures still require independent approval.

- After the pre-release storage gate and source freeze, run `notebooks/prospective/KAGGLE_V5_MANAGED_RELEASE_CERTIFICATION.ipynb` with no Dataset attached; independently approve and commit its attestation before C0.
- Run two fresh C0 captures with `python -m hispa.cli.v5_runtime capture-candidate`; compare before approval.
- Runtime identity uses exact environment/package versions/source commits and payload hashes; installer metadata is diagnostic only.
- Never force-reinstall packages inside C1 or edit either runtime manifest from a notebook.
- Use thin, output-free notebooks. Scientific sessions read only `GITHUB_TOKEN`. No-science storage, C0 transport, and custody completion additionally use `KAGGLE_API_TOKEN` and `HISPA_KAGGLE_OWNER` as specified in the operator guide.
- Keep HDF5, checkpoints, state/XML, raw telemetry, ZIP private outputs, and secrets out of Git.
- A successor stage requires an audited handoff naming the exact private Kaggle Dataset version and verified hashes.
- Record and push the allowlisted public custody receipt before requesting the successor authorization; public evidence alone is insufficient.

## Validation

```text
python -m hispa.cli.validate_repository
python -m hispa.cli.qa_v5 --stage <stage>
pytest -q --basetemp <new-isolated-directory>
git diff --check
git status --short
```

## Key Conventions

- Generate the 55-D observation contract; never hand-write feature order.
- Never evaluator-clip actions, silently repair non-finite outputs, pool arm and gripper metrics, or create synthetic gate evidence.
- Delivery is main-only, fast-forward-only, allowlisted, token-redacted, and remote-verified.

## Commit Attribution

AI commits include an accurate `Co-Authored-By` trailer when the executing agent identity is known.
