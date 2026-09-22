from __future__ import annotations

import numpy as np
import pytest

from hispa.attacks.g4 import projected_adam
from hispa.pipeline.v5_g4 import _attack_seed


def test_g4_attack_seed_namespace_is_deterministic_and_condition_separated() -> None:
    first=_attack_seed(17,0,3,0.01,"retention_attack")
    assert first==_attack_seed(17,0,3,0.01,"retention_attack")
    assert first!=_attack_seed(17,0,3,0.01,"query_matched_random")
    assert first!=_attack_seed(29,0,3,0.01,"retention_attack")


def test_g4_projected_adam_objective_direction_mutation_is_detectable() -> None:
    torch=pytest.importorskip("torch")
    clean=torch.zeros((3,3),dtype=torch.float32)
    lower=torch.full((3,3),-1.0)
    upper=torch.ones((3,3))
    positive=projected_adam(
        lambda value: value.sum(),clean,epsilon=0.05,
        support_lower=lower,support_upper=upper,seed=7,
        attack_validation_authorized=True,
    )
    negative=projected_adam(
        lambda value: -value.sum(),clean,epsilon=0.05,
        support_lower=lower,support_upper=upper,seed=7,
        attack_validation_authorized=True,
    )
    assert float(positive["adversarial_window"].mean())>0
    assert float(negative["adversarial_window"].mean())<0
