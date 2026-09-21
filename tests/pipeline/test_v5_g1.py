from __future__ import annotations

from hispa.mamba_reference.fidelity import PINNED_MAMBA_COMMIT


def test_g1_pin_is_exact() -> None:
    assert PINNED_MAMBA_COMMIT == "a07faffa36a7b89e754b5de972418475bcdd77b6"
