from __future__ import annotations

import numpy as np
import pytest

from hispa.pipeline.v5_g0b import _TrainWindows


def test_reference_training_windows_are_postpadded(tmp_path) -> None:
    h5py=pytest.importorskip("h5py")
    path=tmp_path/"x.hdf5"
    keys=("a",)
    with h5py.File(path,"w") as h:
        d=h.create_group("data/demo_0");o=d.create_group("obs")
        o.create_dataset("a",data=np.zeros((2,55),dtype=np.float32))
        d.create_dataset("actions",data=np.asarray([[0,0,0,0,0,0,-1],[0,0,0,0,0,0,1]],dtype=np.float32))
    ds=_TrainWindows(path,["demo_0"],keys)
    first=ds[0]
    assert first["mask"].tolist()==[1.0]+[0.0]*9
    assert np.all(first["observations"][1:]==0)
    assert np.all(first["actions"][1:]==0)
