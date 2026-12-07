import atexit
import contextlib
import os
import shutil
import tempfile

import autograd
import matplotlib.pyplot as plt
import numpy as np
import tidy3d.web as web
import jax
import jax.nn as nn
import jax.numpy as jnp
import autograd.numpy as anp
from autograd.tracer import getval
from jax.debug import print as jprint

from global_config import ConfigG
from optimizer import config
from problems.metalens.simulation.objective import _log
from problems.metalens.simulation.simulation import printed
from problems.metalens_large.simulation.config_structure import ConfigSim
from problems.metalens_large.simulation.simulation import heat_simulation, make_sim_tidy
from utility.helper import relu


def soft_min(foms, tau=1.):
    """
    Soft minimum over the process variants, so that the worst performing one is optimized for. For a single variant
    it is exactly its figure of merit.
    :param foms: Figures of merit of all process variants [V].
           tau: Temperature of the soft minimum.
    :return: Soft minimum of foms.
    """
    return -tau * (nn.logsumexp(-foms / tau, axis=-1) - jnp.log(foms.shape[-1]))  # 1/n term pulled out


def r_s_kernel(x, y):
    k = 2 * np.pi / ConfigSim.wavelength
    dz = ConfigSim.z_focus - ConfigSim.z_prop_monitor
    R = np.sqrt(x[:, None]**2 + y[None, :]**2 + dz**2)
    area = np.gradient(x)[:, None] * np.gradient(y)[None, :]
    return dz / (2 * np.pi * R**2) * (1 / R - 1j * k) * np.exp(-1j * k * R) * area

def ideal_phase(x, y):
    k = 2 * np.pi / ConfigSim.wavelength
    dz = ConfigSim.z_focus - ConfigSim.z_prop_monitor
    return -k * (np.sqrt(x[:, None]**2 + y[None, :]**2 + dz**2) - dz)


def focal_field(sim_data):
    Ex = sim_data["prop_field_monitor"].Ex.sel(f=ConfigSim.freq0).isel(z=0)
    kernel = r_s_kernel(Ex.x.values, Ex.y.values)
    return anp.sum(Ex.values * kernel), Ex.values, kernel


def phase_overlap(sim_data):
    Ex = sim_data["prop_field_monitor"].Ex.sel(f=ConfigSim.freq0).isel(z=0)
    x, y = Ex.x.values, Ex.y.values
    aperture = (np.abs(x)[:, None] <= ConfigSim.lens_size) & (np.abs(y[None, :]) <= ConfigSim.lens_size)
    weights = np.gradient(x)[:, None] * np.gradient(y)[None, :] * aperture
    return anp.sum(Ex.values * np.exp(-1j * ideal_phase(x, y)) * weights), Ex.values, weights

# tidy3d can only load results from a file. They go to a temporary folder in RAM (/dev/shm, never on the disk), which is
# emptied as soon as the data is loaded and removed when the program ends.
TMP_DIR = tempfile.mkdtemp(prefix="tidy3d_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
atexit.register(shutil.rmtree, TMP_DIR, ignore_errors=True)


def clear_tmp():
    """Deletes all files tidy3d downloaded, only call it once the simulation data is loaded."""
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    os.makedirs(TMP_DIR, exist_ok=True)


def delete_tasks():
    """
    Deletes all tasks (forward and adjoint) of ConfigSim.folder_name on the tidy3d server and the downloaded files in
    TMP_DIR. Only call it once the results are loaded and the gradient is computed.
    """
    for task in web.get_tasks(folder=ConfigSim.folder_name):
        web.delete(task["task_id"])
    clear_tmp()


I_REF = None  # Set by reference_overlap, normalizes the focal plane plots


def reference_overlap():
    global I_REF
    sim_data = web.run(make_sim_tidy(np.zeros(ConfigSim.rho_shape)), path=os.path.join(TMP_DIR, "reference.hdf5"), task_name="reference", folder_name=ConfigSim.folder_name, verbose=False)
    _, Ex, weights = phase_overlap(sim_data)
    I_REF = np.sum(np.abs(Ex) * weights)**2
    clear_tmp()
    return I_REF


def focal_plane(Ex, phase, weights, block=10, n_fft=2048, half_width=150):
    """
    Intensity in the focal plane from one FFT (Fresnel, accurate for the small NA): the field without the ideal lens
    phase is Fourier transformed, its zero frequency is exactly the overlap of the objective.
    :param Ex: Ex on the monitor plane.
    :param phase: Ideal lens phase on the monitor plane.
    :param weights: Cell areas inside the lens aperture.
    :param block: Number of cells summed per axis before the FFT, the sum keeps the overlap.
    :param n_fft: Size of the zero padded FFT, sets the sampling in the focal plane.
    :param half_width: Half width of the plotted focal plane [um].
    :return: (Intensity normalized to the ideal lens so the centre is eta, focal plane coordinates [um]).
    """
    E = getval(Ex) * np.exp(-1j * phase) * weights  # Only a diagnostic, no gradient
    nx, ny = (s // block * block for s in E.shape)
    E = E[:nx, :ny].reshape(nx // block, block, ny // block, block).sum(axis=(1, 3))
    intensity = np.abs(np.fft.fftshift(np.fft.fft2(E, s=(n_fft, n_fft)))) ** 2 / I_REF
    du = ConfigSim.wavelength * (ConfigSim.z_focus - ConfigSim.z_prop_monitor) / (n_fft * block * ConfigSim.dl)
    u = (np.arange(n_fft) - n_fft // 2) * du
    keep = np.abs(u) <= half_width
    return intensity[np.ix_(keep, keep)], u[keep]


def plot_focal_plane(sim_data):
    """
    Saves the focal plane intensity of one simulation to the progression folder.
    :param sim_data: Simulation data containing the monitor plane.
    """
    Ex = sim_data["prop_field_monitor"].Ex.sel(f=ConfigSim.freq0).isel(z=0)
    weights = phase_overlap(sim_data)[2]
    intensity, u = focal_plane(Ex.values, ideal_phase(Ex.x.values, Ex.y.values), weights)

    os.makedirs(f"{ConfigG.PATH}progression", exist_ok=True)
    plt.imshow(intensity.T, origin='lower', extent=(u[0], u[-1], u[0], u[-1]), cmap='magma')
    plt.colorbar(label="Intensity / ideal peak")
    plt.xlabel(r"x ($\mathrm{\mu}$m)")
    plt.ylabel(r"y ($\mathrm{\mu}$m)")
    plt.title(rf"$\eta$ = {intensity[len(u) // 2, len(u) // 2]:.3f}")
    plt.savefig(f"{ConfigG.PATH}progression/focal_plane_{config.cur_it:03d}.png")
    plt.close()


def focus_variants_ag(rho_variants):
    sims = {f"variant_{i}": make_sim_tidy(rho_variants[i]) for i in range(len(rho_variants))}
    batch = web.run_async(sims, folder_name=ConfigSim.folder_name, path_dir=TMP_DIR, verbose=False)
    plot_focal_plane(batch[f"variant_{len(sims) // 2}"])  # Nominal variant, no extra simulation
    return anp.stack([anp.abs(phase_overlap(batch[name])[0])**2 for name in sims])

@jax.custom_vjp
def focus_variants(rho_variants):
    with contextlib.chdir(TMP_DIR):  # Files tidy3d writes into the working directory end up in TMP_DIR
        intensities = jnp.asarray(focus_variants_ag(np.asarray(rho_variants)))
    clear_tmp()
    return intensities

def focus_variants_fwd(rho_variants):
    with contextlib.chdir(TMP_DIR):  # Forward and adjoint runs, see above
        vjp, intensities = autograd.make_vjp(focus_variants_ag)(np.asarray(rho_variants))
        grads = vjp(np.ones(len(intensities)))
    clear_tmp()  # Everything is loaded, the files are not needed anymore
    return jnp.asarray(intensities), jnp.asarray(grads)

def focus_variants_bwd(grads, g):
    return (g[:, None, None, None] * grads, )

focus_variants.defvjp(focus_variants_fwd, focus_variants_bwd)




def objective_em_heat_f(init_projection, filter, projection, I_ref, init_values):
    init_values = jnp.asarray(init_values)

    def objective(rho):
        # Only the inputs are kept for the backward pass: the printing chain (design filter, writing pattern, dose,
        # projection) and the heat solves of each variant are recomputed there, one at a time
        rho_p = jax.checkpoint(lambda r: printed(r, init_projection, filter, projection))(rho)
        eta = focus_variants(rho_p) / I_ref
        heat = jnp.stack([jnp.stack(jax.checkpoint(heat_simulation)(r)[:2]) for r in rho_p])
        n_heat = (heat - init_values) / init_values
        foms = eta * (1 - jnp.linalg.norm(relu(n_heat), axis=1))
        fom_min = jnp.min(foms)

        _log({"eta": eta, "n_heat": n_heat, "fom": foms, "fom_min": fom_min})
        return fom_min, (eta, rho_p[len(rho_p) // 2])
    return objective