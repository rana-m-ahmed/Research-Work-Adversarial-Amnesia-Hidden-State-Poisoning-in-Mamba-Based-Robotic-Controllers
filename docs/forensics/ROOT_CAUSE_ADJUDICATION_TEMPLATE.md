# Root-Cause Adjudication Template

Classification values are limited to `CONFIRMED`, `PARTIALLY_SUPPORTED`, `UNRESOLVED`, and `NOT_TESTED`.

## Immutable case identity

- Original run: `20260819T182222Z`
- Original decision: `FAIL`
- Evidence-producing commit: `525855676f713cd1638d464d0a11cee0028fff8b`
- Checkpoint SHA-256: `484146dd0b8b1fc78e680ee8f9c08ec0226db464e8e799b71b945510b9128c1c`
- Forensic run:
- Forensic ledger SHA-256:

## Hypothesis ledger

| Hypothesis | Status | Direct evidence | Counterevidence | First divergent operation | Remaining test |
|---|---|---|---|---|---|
| GMM sampling | UNRESOLVED | | | | |
| Post-network action transformation | UNRESOLVED | | | | |
| Recurrent-state lifecycle | UNRESOLVED | | | | |
| RNG lifecycle | UNRESOLVED | | | | |
| CUDA/RNN nondeterminism | NOT_TESTED | | | | |
| Simulator/controller restoration | NOT_TESTED | | | | |
| Hybrid dataset mismatch | NOT_TESTED | | | | |
| Validation-loss pathology | PARTIALLY_SUPPORTED | retained loss is extremely large | no protocol threshold | | dynamic recomputation |

## Required causal statement

Root cause: `[specific component and mechanism or UNRESOLVED]`

Invalid-action subtype: `[reason, dimensions, magnitude, timestep distribution]`

Repeat instability: `[same or separate mechanism, with direct evidence]`

Mitigation: `[how the change removes the cause rather than hiding it]`

Residual risks: `[quantified unresolved risks]`

New protocol implication: `[what must be prospectively frozen]`

## Governance result

- Scientific evidence: `false`
- Modifies v4 decision: `false`
- Authorizes collection: `false`
- Uses locked test: `false`
