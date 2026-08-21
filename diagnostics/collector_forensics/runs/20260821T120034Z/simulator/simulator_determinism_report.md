# Simulator determinism report

Fixed-action replay is separated from policy inference. Warm-start, controller, interpolator, robot-cache, and reset-RNG restoration remain unresolved unless captured by a later runtime-specific hook. The v4 run did not retain its initial Torch/CUDA RNG state, so these new stochastic closed-loop traces diagnose mechanisms but are not represented as bit-exact reproductions of the original action traces.
