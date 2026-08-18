# Clean-Start Validation Report

**Validation date:** 2026-08-18  
**Validation baseline commit:** `55be11b29208b8fe2d7f28f75c02970f4825e82a`  
**Branch:** `main`  
**Archive tag:** `pilot-v2-final` in the separate v2 repository

## Preserved

The v2 pilot was preserved locally at commit `fac07900f660f0debb5d93b833853c1743e363d1`, branch `archive/pilot-v2-final`, and annotated tag `pilot-v2-final`. Its archive manifest, high-value artifact hashes, branch/tag state, environment inventory, and known-failure record were added without history rewriting or remote push.

## Migrated and rewritten

No scientific v2 code or evidence was migrated. Generic capabilities were independently reconstructed: strict authorization, gate-result validation, SHA-256 records, atomic JSON writing, HDF5 inspection, and generated-schema primitives. All scientific paths remain unimplemented by design: environment/controller/gripper, Mamba/model, training, clean evaluator, causal-memory analysis, attacks, and statistics.

## Validation evidence

* `python -m hispa.cli.validate_repository` returned `VALID`.
* `pytest -q` returned **8 passed, 20 xfailed**. The xfails are named,
  strict `not_implemented_expected_failure` specifications for unimplemented
  scientific components; no placeholder test is reported as passing.
* The tracked-file secret scan found no token/key/private-key pattern match and
  no tracked `.env` file.
* The v3 repository has no configured remote, no v2 source/evidence directory,
  and `.gitignore` excludes datasets, checkpoints, artifacts, and credentials.
* All six authorization flags are false. Notebook 00 is authorized only for
  lineage; every later notebook calls a denied authorization transition.
* Notebook JSON was parsed and contains no outputs or execution counts.

## Remaining risks

The exact dataset and runtime are unresolved; HDF5 tooling requires `h5py` in a
Kaggle environment for real inspection. No simulator, replay, training, test
access, attack, or scientific claim has occurred. Mutation specifications must
be converted from xfail to real tests as their governed components are built.

## Exact next recommended action

Execute Notebook 00 only: identify the candidate dataset by artifact, inspect
its HDF5 metadata, calculate its SHA-256, generate the canonical observation
schema and dependency graph, and record the resulting manifests. Do not begin
G0, model training, memory testing, or attack execution.
