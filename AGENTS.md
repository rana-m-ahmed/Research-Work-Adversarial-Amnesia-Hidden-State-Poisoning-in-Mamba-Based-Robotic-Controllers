# v3.1 Governance Instructions

The hardened v3.1 plan is authoritative. No downstream gate may run before its
upstream authorization. Never hand-write observation order, identify a dataset
by filename alone, create mocked/synthetic gate evidence, default missing
metrics, clip actions in an evaluator, pool arm and gripper RMSE, use an
unbounded arm head, or apply Sigmoid before BCEWithLogitsLoss. Do not execute an
attack before G3, access locked test data before attack lock, alter configuration
after test access, or use old v2 evidence as v3 evidence. Every artifact needs
hashes and provenance. Use thin notebooks that call `src/hispa` modules.
