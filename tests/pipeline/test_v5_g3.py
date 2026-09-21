from __future__ import annotations

import numpy as np
import pytest

from hispa.carryover.analysis import freeze_pre_state_threshold, zero_ssm_preserve_convolution
from hispa.mamba_reference.mamba1 import Mamba1State


def test_g3_tau_s_is_training_quantile() -> None:
    values=[1.0,2.0,3.0,4.0,5.0]
    assert freeze_pre_state_threshold(values)==pytest.approx(np.quantile(values,0.20))


def test_g3_ssm_reset_preserves_convolution() -> None:
    torch=pytest.importorskip("torch")
    state=Mamba1State(torch.randn(1,4,3),torch.randn(1,4,2))
    reset=zero_ssm_preserve_convolution(state)
    assert torch.equal(reset.convolution,state.convolution)
    assert torch.count_nonzero(reset.ssm)==0
    assert torch.count_nonzero(state.ssm)!=0
