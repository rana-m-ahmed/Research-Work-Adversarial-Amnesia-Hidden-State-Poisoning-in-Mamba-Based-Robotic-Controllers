from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hispa.pipeline.v5_g0b import _TrainWindows
from hispa.pipeline.v5_preprocessing import Normalizer


def test_reference_training_windows_are_postpadded_and_normalized(tmp_path) -> None:
    h5py=pytest.importorskip("h5py")
    path=tmp_path/"x.hdf5"
    keys=("a",)
    with h5py.File(path,"w") as h:
        d=h.create_group("data/demo_0");o=d.create_group("obs")
        o.create_dataset("a",data=np.full((2,55),2.0,dtype=np.float32))
        d.create_dataset("actions",data=np.asarray([[0,0,0,0,0,0,-1],[0,0,0,0,0,0,1]],dtype=np.float32))
    stats=tmp_path/"normalization.npz"
    np.savez(stats,a__mean=np.ones(55,dtype=np.float32),a__scale=np.full(55,2.0,dtype=np.float32))
    normalizer=Normalizer({"ordered_keys":["a"],"features":[{"identifier":"a","width":55}]},stats)
    ds=_TrainWindows(path,["demo_0"],keys,normalizer)
    first=ds[0]
    assert first["mask"].tolist()==[1.0]+[0.0]*9
    assert np.allclose(first["observations"][0],0.5)
    assert np.all(first["observations"][1:]==0)
    assert np.all(first["actions"][1:]==0)
