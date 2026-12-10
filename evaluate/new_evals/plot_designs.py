"""
Plots the design region of a small metalens result (problems/metalens/_run.py): density (design variable), writing
pattern, accumulated dose (nominal laser power) and final design, each as an x-z cross section through the lens centre.
Only the structure itself is drawn (no axes, frames or colorbars) and all images have the same size. Saved next to the
h5 file.

Usage: python -m evaluate.new_evals.plot_designs path/to/data_0_inf.h5
"""
import sys

import h5py
import jax
import matplotlib.pyplot as plt
import numpy as np

from filtering._filter_loader import filter_loader
from filtering.dose_model.config_print import ConfigPrint
from filtering.dose_model.utils_dose_sim import calc_psf_GT
from problems.metalens.simulation.config_structure import ConfigSim
from utility.helper import split_int

jax.config.update("jax_enable_x64", True)

# path = sys.argv[1]
path = "/scratch/local/okuster/data/dlw_metalens/plots_large_metalens/plots_large_metalens/plots_large_metalens/data_0_inf.h5"
with h5py.File(path, "r") as f:
    grp = f["lens_3d"]
    density = grp["rho_design"][:]  # Quadrant, the lens centre is at the end
    written = grp["rho"][:]  # Writing pattern (after the initial projection), quadrant
    final = (grp["eps_normal"][:] - ConfigSim.epsilon[0]) / (ConfigSim.epsilon[1] - ConfigSim.epsilon[0])  # Full domain

resolution = round(density.shape[2] / ConfigSim.rho_shape[2])
dose = np.asarray(filter_loader("dose_conv", resolution, ConfigPrint.lp, calc_psf_GT(resolution))(written))
buffer = int(ConfigSim.buffer_side * resolution)


def lens(quadrant):
    """
    Full lens from a quadrant like build_eps: the side buffer at the centre is cropped and the quadrant mirrored.
    :param quadrant: Quadrant of the lens [nx, ny, nz].
    :return: Design region of the full lens [2 (nx - buffer), 2 (ny - buffer), nz].
    """
    q = quadrant[:-buffer, :-buffer]
    q = np.concatenate([q, np.flip(q, axis=0)], axis=0)
    return np.concatenate([q, np.flip(q, axis=1)], axis=1)


# The final design is saved for the whole simulation domain, its design region is cut out like build_eps placed it
shape = lens(density).shape
x0, y0 = (split_int(final.shape[i] - shape[i])[0] for i in range(2))
z0 = int(np.ceil((ConfigSim.buffer_bottom + ConfigSim.dpml) * resolution))
final = final[x0:x0 + shape[0], y0:y0 + shape[1], z0:z0 + shape[2]]

for name, data in (("density", lens(density)), ("writing_pattern", lens(written)), ("dose", lens(dose)),
                   ("final_design", final)):
    # x-z plane through the lens centre. The writing pattern is only non-zero on the hatching lines, so its plane is
    # the written line closest to the centre.
    rows = np.arange(data.shape[1])
    if name == "writing_pattern":
        rows = rows[data.sum(axis=(0, 2)) > 0]
    plane = data[:, rows[np.argmin(np.abs(rows - data.shape[1] // 2))]]

    # The design variable often only varies slightly around its start value, so its colour scale is stretched to its
    # own range (1st to 99th percentile), the others are shown from 0 to 1
    vmin, vmax = np.percentile(plane, [1, 99]) if name == "density" else (0, 1)
    print(f"{name}: values {plane.min():.3f} to {plane.max():.3f}, shown from {vmin:.3f} to {vmax:.3f}")

    fig = plt.figure(figsize=(8, 8 * plane.shape[1] / plane.shape[0]))  # Same shape for all, so the same size
    ax = fig.add_axes([0, 0, 1, 1])  # The image fills the whole figure
    ax.imshow(plane.T, origin="lower", cmap="binary", vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    ax.axis("off")
    fig.savefig(path.replace(".h5", f"_{name}.png"), dpi=300)
    plt.close(fig)
