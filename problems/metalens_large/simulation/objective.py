import autograd
import numpy as np
import tidy3d.web as web
import jax
import jax.nn as nn
import jax.numpy as jnp
import autograd.numpy as anp
from jax.debug import print as jprint

from problems.metalens.simulation.objective import soft_min, _log
from problems.metalens.simulation.simulation import printed
from problems.metalens_large.simulation.config_structure import ConfigSim
from problems.metalens_large.simulation.simulation import heat_simulation, make_sim_tidy
from utility.helper import relu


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

def delete_tasks():
    """
    Deletes all tasks (forward and adjoint) of ConfigSim.folder_name on the tidy3d server. Only call it once the
    results are downloaded and the gradient is computed.
    """
    for task in web.get_tasks(folder=ConfigSim.folder_name):
        web.delete(task["task_id"])

def reference_overlap():
    sim_data = web.run(make_sim_tidy(np.zeros(ConfigSim.rho_shape)), task_name="reference", folder_name=ConfigSim.folder_name, verbose=False)
    _, Ex, weights = phase_overlap(sim_data)
    return np.sum(np.abs(Ex) * weights)**2

def focus_variants_ag(rho_variants):
    sims = {f"variant_{i}": make_sim_tidy(rho_variants[i]) for i in range(len(rho_variants))}
    batch = web.run_async(sims, folder_name=ConfigSim.folder_name, verbose=False)
    return anp.stack([anp.abs(phase_overlap(batch[name][0]))**2 for name in sims])

@jax.custom_vjp
def focus_variants(rho_variants):
    intensities = jnp.asarray(focus_variants_ag(np.asarray(rho_variants)))
    delete_tasks()
    return intensities

def focus_variants_fwd(rho_variants):
    vjp, intensities = autograd.make_vjp(focus_variants_ag)(np.asarray(rho_variants))
    grads = vjp(np.ones(len(intensities)))
    delete_tasks()  # Iteration done: the forward and the adjoint results are downloaded
    return jnp.asarray(intensities), jnp.asarray(grads)

def focus_variants_bwd(grads, g):
    return (g[:, None, None, None] * grads, )

focus_variants.defvjp(focus_variants_fwd, focus_variants_bwd)




def objective_em_heat_f(init_projection, filter, projection, I_ref, init_values):
    init_values = jnp.asarray(init_values)

    def objective(rho):
        rho_p = printed(rho, init_projection, filter, projection)
        eta = focus_variants(rho_p) / I_ref
        heat = jnp.stack([jnp.stack(heat_simulation(r)[:2]) for r in rho_p])
        n_heat = (heat - init_values) / init_values
        foms = eta * (1 - jnp.linalg.norm(relu(n_heat), axis=1))
        fom_min = soft_min(foms)

        _log({"eta": eta, "n_heat": n_heat, "fom": foms, "fom_min": fom_min})
        return fom_min, (eta, rho_p[len(rho_p) // 2])
    return objective