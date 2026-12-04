"""
Plots the full structure of a small metalens result (problems/metalens/_run.py): density (design variable), writing
pattern, accumulated dose (nominal laser power) and final design, each as an x-z cross section through the centre of
the whole simulation domain (mirrored lens, substrate below, air above). Saved next to the h5 file.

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

path = sys.argv[1]
with h5py.File(path, "r") as f:
    grp = f["lens_3d"]
    density = grp["rho_design"][:]  # Quadrant, the lens centre is at the end
    written = grp["rho"][:]  # Writing pattern (after the initial projection), quadrant
    final = (grp["eps_normal"][:] - ConfigSim.epsilon[0]) / (ConfigSim.epsilon[1] - ConfigSim.epsilon[0])  # Full domain

resolution = round(density.shape[2] / ConfigSim.rho_shape[2])
dose = np.asarray(filter_loader("dose_conv", resolution, ConfigPrint.lp, calc_psf_GT(resolution))(written))
bottom = int(np.ceil((ConfigSim.buffer_bottom + ConfigSim.dpml) * resolution))  # Substrate (incl. PML) below the lens


def full_setup(quadrant):
    """
    Places a quadrant into the whole simulation domain like build_eps: the side buffer at the centre is cropped, the
    quadrant mirrored and padded with air at the sides and on top. The substrate rows are left empty (NaN).
    :param quadrant: Quadrant of the lens [nx, ny, nz].
    :return: Whole domain [Nx, Ny, Nz].
    """
    buffer = int(ConfigSim.buffer_side * resolution)
    q = quadrant[:-buffer, :-buffer]
    q = np.concatenate([q, np.flip(q, axis=0)], axis=0)
    q = np.concatenate([q, np.flip(q, axis=1)], axis=1)
    domain = [int(np.ceil(s * resolution)) for s in ConfigSim.simulation_domain_shape]
    q = np.pad(q, [split_int(domain[0] - q.shape[0]), split_int(domain[1] - q.shape[1]),
                   (0, int(np.ceil((ConfigSim.space_top + ConfigSim.dpml) * resolution)))])
    return np.pad(q, [(0, 0), (0, 0), (bottom, 0)], constant_values=np.nan)


final[..., :bottom] = np.nan  # Same look as the others, the substrate is drawn separately
for name, data, cmap in (("density", full_setup(density), "binary"), ("writing_pattern", full_setup(written), "binary"),
                         ("dose", full_setup(dose), "inferno"), ("final_design", final, "binary")):
    plane = data[:, data.shape[1] // 2]  # x-z plane through the lens centre
    width, z0 = plane.shape[0] / resolution, -bottom / resolution
    cmap = plt.get_cmap(cmap).copy()
    cmap.set_bad("lightsteelblue")  # Substrate

    plt.figure(figsize=(8, 5))
    plt.imshow(plane.T, origin="lower", cmap=cmap, vmin=0, vmax=1,
               extent=(-width / 2, width / 2, z0, z0 + plane.shape[1] / resolution))
    plt.colorbar(label=name.replace("_", " "))
    plt.xlabel(r"x ($\mathrm{\mu}$m)")
    plt.ylabel(r"z ($\mathrm{\mu}$m)")
    plt.title(f"{name.replace('_', ' ').capitalize()} (substrate surface at z = 0)")
    plt.tight_layout()
    plt.savefig(path.replace(".h5", f"_{name}.png"), dpi=300)
    plt.close()
