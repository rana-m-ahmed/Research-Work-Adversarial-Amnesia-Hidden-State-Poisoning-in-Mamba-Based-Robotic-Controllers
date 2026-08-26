# HiSPA Route B Re-Pilot Protocol v5.0 — DRAFT / UNAUTHORIZED

This package is a prospective template only. It is not approved, not locked, not scientific evidence, and authorizes no collection, G0, training, history analysis, attacks, or locked-test access. The immutable v4 collector qualification remains `FAIL`.

## Entry conditions

Independent review must first accept a completed collector root-cause adjudication. All v5 JSON contracts must then be finalized and hash-locked in one prospective protocol commit before any new training or qualification state is generated.

A newly rerun 01a bundle may be retained through the prospective-cohort intake only. It is a candidate input record, not a replacement for the immutable v4 collector bundle and not a completed v5 training or qualification attempt. It cannot be supplied to the historical F00--F05 commands. Its intake hash manifest is not an approval, lock, or authorization.

## Proposed collector acquisition

If candidate F03 classifies the hybrid mismatch as `SMALL` and F04 resolves the failed collector mechanism, train the bounded deterministic heterogeneous BC-RNN on the candidate hybrid dataset. If the mismatch is `SUBSTANTIAL`, use only the declared deterministic privileged-state Lift expert directly for collection. If candidate F03 is `INVALID`, no route is authorized. Privileged cube state is disclosed. Teleoperation and undeclared rescue routes are prohibited.

## Proposed architecture

The policy consumes the machine-generated canonical 55-D observation. A nonlinear encoder feeds a recurrent trunk. The arm head emits exactly six environment-space commands through final `tanh`; no action unnormalization follows it. A two-logit gripper head maps argmax directly to `-1` or `+1`. Inference is deterministic and recurrent state is reset exactly once at each episode start.

## Qualification namespace

Qualification uses a fresh, prospectively generated 50-state namespace. No state, XML, seed, or identifier from v4 run `20260819T182222Z` may enter it. Retain the v4 thresholds: at least 45/50 successes per repetition, at least 0.90 per repetition, zero numerical failures, invalid actions, clipping events, and label disagreements. Add zero invalid timesteps, zero arm exceedance, finite recurrent states, exact gripper commands, identical initial recurrent hashes, identical designated-canary raw-action trace hashes, complete telemetry, and valid artifact hashes.

## Attempt and tuning limits

The master namespace is `SeedSequence(20260825)`. Exactly three children are spawned once. Children zero and one each call `generate_state(1)[0]` to produce the two collector seeds recorded in `training_contract_draft.json`; no alternate derivation is permitted. Child two spawns 50 children that generate the qualification seeds recorded in `seed_namespace_draft.json`. Their values are locked before execution, while their resulting simulator state and XML identities are generated only after protocol lock and must be disjoint from v4. Collector training is limited to the two training seeds and at most two attempts. Training uses sequence length 10, AdamW (`lr=1e-4`, `weight_decay=1e-4`), batch size 64, at most 500 epochs, validation every 25 epochs, gradient norm clipping at 1.0, Huber arm loss (delta 1.0), categorical gripper loss, and equal loss weights. The earliest minimum complete-trajectory validation-loss checkpoint is selected per seed, then the minimum-loss seed is chosen with a lower-seed tie break. Rollout-based checkpoint cherry-picking and post-result thresholds are prohibited. Every failed attempt is retained.

Collection is capped at 250 attempts and accepts the first 200 successful, structurally valid trajectories. Every rejected or failed attempt and reason is retained. The trajectory split is exactly 140/30/30 with seed 20260724. HDF5 datasets remain private and outside Git.

## Authorization

Approval of this draft does not itself authorize collection. A separate prospective lock and authorization transition is required. Downstream G0, Mamba, history, attack, and test authorization remain false until their gates independently pass.
