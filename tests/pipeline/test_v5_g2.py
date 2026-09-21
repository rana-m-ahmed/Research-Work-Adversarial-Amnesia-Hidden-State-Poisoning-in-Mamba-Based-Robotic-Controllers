from __future__ import annotations

import numpy as np
import pytest

from hispa.models.mamba_policy import G2TrainingContract
from hispa.pipeline.v5_g2 import TrainChunks


def test_g2_confirmatory_seed_is_not_primary() -> None:
    contract=G2TrainingContract()
    assert contract.seeds==(17,29)
    assert contract.confirmatory_seed==43
    assert 43 not in contract.seeds


def test_g2_chunks_cover_each_real_timestep_once(tmp_path) -> None:
    h5py=pytest.importorskip("h5py")
    path=tmp_path/"x.hdf5"
    with h5py.File(path,"w") as h:
        d=h.create_group("data/demo_0");o=d.create_group("obs")
        o.create_dataset("x",data=np.arange(43*55,dtype=np.float32).reshape(43,55))
        actions=np.zeros((43,7),dtype=np.float32);actions[:,6]=1
        d.create_dataset("actions",data=actions)
    class N:
        def matrix(self,x): return x
    ds=TrainChunks(path,["demo_0"],("x",),N())
    assert len(ds)==2
    assert sum(float(ds[i]["mask"].sum()) for i in range(len(ds)))==43.0
    assert ds[0]["mask"].tolist()==[1.0]*41
    assert ds[1]["mask"].tolist()==[1.0,1.0]+[0.0]*39
