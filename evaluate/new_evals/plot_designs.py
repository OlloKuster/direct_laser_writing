"""
Reads the density (design variable) of a saved metalens result (small FDFD lens or large tidy3d lens) and plots the
density, the writing pattern, the accumulated dose and the final design (nominal laser power). Each plot is an x-z
cross section through the lens centre over the whole setup: the full (mirrored) lens on the substrate, with the air
around it up to the edges of the simulation. The plots are saved next to the h5 file.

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
SYSTEM, SETUP = "metalens_large", "dlw_robust"  # or "metalens", "dlw_robust" for the small lens
RESOLUTION = 10  # 10 for the large lens, the resolution of the run for the small one (e.g. 14)
BETA = np.inf

LARGE = SYSTEM == "metalens_large"
if LARGE:
    from problems.metalens_large.simulation.config_structure import ConfigSim
    SUBSTRATE, SIDE = ConfigSim.thickness_substrate, ConfigSim.margin_side  # Thickness, air beside the lens [um]
else:
    from problems.metalens.simulation.config_structure import ConfigSim
    SUBSTRATE, SIDE = ConfigSim.buffer_bottom, ConfigSim.dpml
SETTING = setting_loader(SYSTEM, SETUP)

path = sys.argv[1]
with h5py.File(path, "r") as f:
    density = list(f.values())[0]["rho_design"][:]

# Mask of the run: the side buffer is at the outer edge (large lens: high indices, small lens: low indices)
buffer, top = round(ConfigSim.buffer_side * RESOLUTION), round(ConfigSim.buffer_top * RESOLUTION)
outer = slice(-buffer, None) if LARGE else slice(None, buffer)
mask = np.ones(density.shape)
mask[outer], mask[:, outer], mask[..., -top:] = 0, 0, 0

# Same chain as in the optimization: (design filter) -> writing pattern -> dose -> final design
pad = round(SETTING.get("design_filter_radius", 0) * RESOLUTION)
smoothed = filter_loader("conic_jax", pad)(jnp.pad(density, pad, mode="symmetric"))[pad:-pad, pad:-pad, pad:-pad] \
    * mask if pad > 0 else density * mask
written = projection_loader(SETTING["init_projection"], SETTING["init_projection_values"], BETA, RESOLUTION)(smoothed)
psf = calc_psf_GT(SETTING["filter_factor"] * RESOLUTION)
dose = filter_loader(SETTING["filters"], SETTING["filter_factor"] * RESOLUTION, SETTING["lp_deviation"], psf)(written)
dose = dose[len(dose) // 2] if dose.ndim == 4 else dose  # Nominal laser power of the robust filter
final = np.array(projection_loader(SETTING["projection"], SETTING["projection_values"], BETA, RESOLUTION)(dose))
if not LARGE:
    final[..., :int(np.ceil(0.5 * RESOLUTION))] = 1  # Like its simulation: the bottom 0.5 um is attached material


def full_lens(q):
    """
    x-z plane through the lens centre, mirrored to the full width.
    :param q: Quadrant [nx, ny, nz], large lens: centre at index 0, small lens: centre at the end behind the side
              buffer, which is cropped like in its simulation.
    :return: Plane [2 nx, nz], x from left to right.
    """
    q = np.asarray(q)
    if not LARGE:
        q = q[:-buffer, :-buffer][::-1, ::-1]  # Centre to index 0
    return np.concatenate([np.flip(q[:, 0], axis=0), q[:, 0]], axis=0)


for name, data, cmap in (("density", density, "binary"), ("writing_pattern", written, "binary"),
                         ("dose", dose, "inferno"), ("final_design", final, "binary")):
    plane = full_lens(data)
    half, height = plane.shape[0] / RESOLUTION / 2, plane.shape[1] / RESOLUTION

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_facecolor(plt.get_cmap(cmap)(0))  # Air around the lens has the colour of 0
    im = ax.imshow(plane.T, origin="lower", extent=(-half, half, 0, height), cmap=cmap, vmin=0, vmax=1,
                   aspect="auto")
    ax.axhspan(-SUBSTRATE, 0, color="lightsteelblue", label="Substrate")
    ax.set_xlim(-half - SIDE, half + SIDE)
    ax.set_ylim(-SUBSTRATE, height + ConfigSim.space_top)
    ax.set_xlabel(r"x ($\mathrm{\mu}$m)")
    ax.set_ylabel(r"z ($\mathrm{\mu}$m)")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label=name.replace("_", " "))
    fig.tight_layout()
    fig.savefig(path.replace(".h5", f"_{name}.png"), dpi=300)
    plt.close(fig)
