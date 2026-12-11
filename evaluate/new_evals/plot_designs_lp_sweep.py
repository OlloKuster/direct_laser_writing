"""
Plots the full structure of a small metalens result (problems/metalens/_run.py): density (design variable), writing
pattern, accumulated dose (nominal laser power) and final design, each as an x-z cross section through the centre of
the whole simulation domain (mirrored lens, substrate below, air above). Saved next to the h5 file.

Usage: python -m evaluate.new_evals.plot_designs path/to/data_0_inf.h5
"""
import sys

import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from filtering._filter_loader import filter_loader
from filtering.dose_model.config_print import ConfigPrint
from filtering.dose_model.utils_dose_sim import calc_psf_GT
from problems.metalens.simulation.config_structure import ConfigSim
from projection._projection_loader import projection_loader
from utility.helper import f2param, split_int

jax.config.update("jax_enable_x64", True)


import pyvista as pv
ids = np.linspace(0, 9, 10)
print(ids)
path = "/scratch/local/okuster/data/dlw_metalens/plots_feature_size_sweep/"
paths = [path + f"data_{int(i)}_inf.h5" for i in ids]
print(paths)
for s in paths:
    # Final design (eps) and |E| (saved in path_solved by a run with PLOT_FIELD), both in the whole domain
    with h5py.File(s, "r") as f:
        eps = f["lens_3d"]["eps"][:]
    # with h5py.File(path_solved, "r") as f:
    #     field = f["field"][:]

    # Same style as evaluate/new_evals/small_metalens.py: structure as contour, field as volume
    p = pv.Plotter(off_screen=True)
    p.add_mesh(pv.wrap(eps).contour(), cmap="binary")
    # p.add_volume(pv.wrap(100 * np.clip(field, 7.5e-3, 100)), cmap="RdBu")
    p.camera_position = "yz"
    # p.add_axes()
    p.camera.elevation = 20
    p.camera.azimuth = -135
    p.remove_scalar_bar()
    p.camera.zoom(1.4)
    p.show(screenshot=s.replace(".h5", "_field_3d.png"))
    p.close()
