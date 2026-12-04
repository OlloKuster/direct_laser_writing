"""
Reads the density (design variable) of a saved result and plots the density, the writing pattern, the accumulated
dose and the final design (nominal laser power) as x-z cross sections, each saved next to the h5 file.

Usage: python -m evaluate.new_evals.plot_designs path/to/data_0_inf.h5
"""
import sys

import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from filtering._filter_loader import filter_loader
from filtering.dose_model.utils_dose_sim import calc_psf_GT
from projection._projection_loader import projection_loader
from settings._setting_loader import setting_loader

jax.config.update("jax_enable_x64", True)

# Has to match the run that produced the file
SETTING = setting_loader("metalens_large", "dlw_robust")
RESOLUTION = 10
BETA = np.inf
Y_INDEX = 0  # Plane of the cross section, 0 is the lens centre of the large lens

path = sys.argv[1]
with h5py.File(path, "r") as f:
    density = list(f.values())[0]["rho_design"][:]

# Same chain as in the optimization: design filter -> writing pattern -> dose -> final design
pad = round(SETTING.get("design_filter_radius", 0) * RESOLUTION)
smoothed = filter_loader("conic_jax", pad)(jnp.pad(density, pad, mode="symmetric"))[pad:-pad, pad:-pad, pad:-pad] \
    if pad > 0 else density
written = projection_loader(SETTING["init_projection"], SETTING["init_projection_values"], BETA, RESOLUTION)(smoothed)
psf = calc_psf_GT(SETTING["filter_factor"] * RESOLUTION)
dose = filter_loader(SETTING["filters"], SETTING["filter_factor"] * RESOLUTION, SETTING["lp_deviation"], psf)(written)
dose = dose[len(dose) // 2] if dose.ndim == 4 else dose  # Nominal laser power of the robust filter
final = projection_loader(SETTING["projection"], SETTING["projection_values"], BETA, RESOLUTION)(dose)

extent = (0, density.shape[0] / RESOLUTION, 0, density.shape[2] / RESOLUTION)
for name, data, cmap in (("density", density, "binary"), ("writing_pattern", written, "binary"),
                         ("dose", dose, "inferno"), ("final_design", final, "binary")):
    plt.figure(figsize=(12, 3))
    plt.imshow(np.asarray(data)[:, Y_INDEX].T, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(label=name.replace("_", " "))
    plt.xlabel(r"x ($\mathrm{\mu}$m)")
    plt.ylabel(r"z ($\mathrm{\mu}$m)")
    plt.tight_layout()
    plt.savefig(path.replace(".h5", f"_{name}.png"), dpi=300)
    plt.close()
