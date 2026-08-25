# V5 Draft Candidate Cohort Review Record

Status: `DRAFT_UNAUTHORIZED`<br>
Decision: `NOT_READY_FOR_LOCK`

## Candidate identity

The retained 01a output is a new candidate cohort, not a recovery of the immutable v4 collector bundle. It was inspected through `prospective_cohort_intake.json` with the following identity:

| Item | SHA-256 / value |
|---|---|
| Candidate cohort ID | `candidate-fc12e898db061f0132d3` |
| Intake record | `6bd05d306f2a113df5c6825526e6db542c69cc6e6a8005c8248eaf46326dc0b4` |
| Intake repository commit | `ad3af0ce5895385428fac88d542493889a5c1ee1` |
| Collector checkpoint | `484146dd0b8b1fc78e680ee8f9c08ec0226db464e8e799b71b945510b9128c1c` |
| Frozen collector configuration | `0467774dab3ef6d4e62b20262eef6168f4b6d741786c4ffcc3a49254a6376cc1` |
| New collector training log | `d7a7a8c741ce5222f8f7c9c00dd4505d4bd142db452ed49bafa8e677bd498e0a` |
| New collector provenance | `f20e14131b58757c70164e09250c5af01858ea540b38d70c1e197edb79d0b00d` |
| Derived bootstrap-training HDF5 | `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa` |
| Bootstrap-training manifest | `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493` |
| Original low-dimensional HDF5 | `18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74` |

The raw bootstrap source remains `68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37`. The candidate manifest binds it to the listed derived HDF5. No HDF5, checkpoint, secret, or private state is committed in this record.

## What this record establishes

- The new private collector bundle validates internally.
- Its derived HDF5 agrees with its bootstrap-training manifest.
- The legacy low-dimensional input matches its locked identity.
- The bundle is distinct from the historical v4 provenance-bearing bundle, so the historical forensic chain cannot be silently replaced.

## What it does not establish

- A cause of the historical v4 collector failure.
- Completion of hybrid mismatch or validation-loss reconstruction.
- A selected collector, a scientific training substrate, or a qualification namespace.
- Any authorization for training, qualification, collection, G0, test access, or F00--F05 execution.

## Review disposition

The candidate input-provenance review is complete. All remaining lock-readiness criteria are blocked until a genuinely independent review resolves the outstanding root-cause and substrate decisions. This document does not sign off, lock, or approve v5.
