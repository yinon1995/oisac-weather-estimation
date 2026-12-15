"""Offline infrastructure checks. No model construction or dataset access."""

import os
import sys

import h5py
import ipykernel
import matplotlib
import netCDF4
import numpy as np
import pandas as pd
import pynncml
import pytest
import scipy
import torch
import torchvision
import xarray as xr


def test_environment():
    assert sys.prefix != sys.base_prefix
    assert pynncml.neural_networks.RNNType.GRU.name == "GRU"
    assert callable(pynncml.scm.rain_estimation.one_step_network)
    assert callable(pynncml.scm.rain_estimation.two_step_network)
    assert callable(pynncml.datasets.load_open_mrg)


def test_local_formats(tmp_path):
    csv = tmp_path / "probe.csv"
    pd.DataFrame({"value": [1]}).to_csv(csv, index=False)
    assert pd.read_csv(csv).value.item() == 1
    path = tmp_path / "probe.nc"
    xr.Dataset({"value": ("index", np.array([1]))}).to_netcdf(path, engine="netcdf4")
    with xr.open_dataset(path, engine="netcdf4") as ds:
        assert ds.value.item() == 1
    with h5py.File(path, "r") as f:
        assert f["value"][0] == 1


def test_cuda():
    if not torch.cuda.is_available():
        if os.environ.get("REQUIRE_CUDA") == "1":
            pytest.fail("CUDA is required but unavailable")
        pytest.skip("CUDA unavailable")
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
          torch.version.cuda, torch.cuda.get_arch_list())
    values = torch.tensor([1.0, 2.0], device="cuda")
    assert (values + 1).tolist() == [2.0, 3.0]
