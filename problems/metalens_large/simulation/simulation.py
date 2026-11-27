from functools import lru_cache

import jax.numpy as jnp
import tidy3d as td
from tidy3d.plugins.autograd import rescale

from problems.metalens_large.simulation.config_structure import ConfigSim
from tofea.fea3d import FEA3D_T
from utility.helper import f2param

def make_sim_tidy(rho):
    lens = td.Structure.from_permittivity_array(
        geometry=td.Box(center=(ConfigSim.lens_size / 2, ConfigSim.lens_size / 2,
                                 ConfigSim.lens_height / 2),
                        size=(ConfigSim.lens_size, ConfigSim.lens_size, ConfigSim.lens_height)),
        eps_data=rescale(rho, ConfigSim.eps[0], ConfigSim.eps[1])
    )

    substrate = td.Structure(
        geometry=td.Box.from_bounds(rmin=(-td.inf, -td.inf, -1000), rmax=(td.inf, td.inf, 0)),
        medium=td.Medium(permittivity=ConfigSim.eps[1])
    )

    lens_mesh = td.MeshOverrideStructure(
        geometry=td.Box(center=(0, 0, ConfigSim.lens_height / 2),
                        size=(2*ConfigSim.lens_size, 2*ConfigSim.lens_size, ConfigSim.lens_height)),
        dl=(ConfigSim.dl,) * 3,
        enforce=True,
    )

    source = td.PlaneWave(
        source_time=td.GaussianPulse(freq0=ConfigSim.freq0, fwidth=ConfigSim.fwidth),
        center=(0, 0, ConfigSim.z_source),
        size=(td.inf, td.inf, 0),
        direction='+',
        pol_angle=0 # Ex
    )

    prop_field_monitor = td.FieldMonitor(
        center=(0, 0, ConfigSim.z_prop_monitor),
        size=(td.inf, td.inf, 0),
        freqs=[ConfigSim.freq0],
        fields=["Ex"],
        name="prop_field_monitor"
    )

    field_xz = td.FieldMonitor(
        center=(0, 0, ConfigSim.center_z),
        size=(td.inf, 0, td.inf),
        freqs=[ConfigSim.freq0],
        name="field_xz"
    )

    sim = td.Simulation(
        size=(ConfigSim.lx, ConfigSim.ly, ConfigSim.lz),
        center=(0, 0, ConfigSim.center_z),
        grid_spec=td.GridSpec.auto(wavelength=ConfigSim.wavelength,
                                   min_steps_per_wvl=ConfigSim.min_steps_per_wl,
                                   override_structures=[lens_mesh]),
        structures=[substrate, lens],
        sources=[source],
        monitors=[prop_field_monitor, field_xz],
        run_time=ConfigSim.run_time,
        boundary_spec=td.BoundarySpec.all_sides(boundary=td.PML()),
        medium=td.Medium(permittivity=ConfigSim.eps[0]),
        symmetry=(-1, 1, 0)
    )

    return sim


@lru_cache(maxsize=None)
def heat_fems(shape):
    """
    FEM-models of the material and the void for a (downscaled) design shape. They are built only once, since their
    assembly indices take several GB for the large lens and can be shared by all variants and iterations.
    :param shape: Shape of the downscaled printed density.
    :return: (FEM of the material, FEM of the void).
    """
    # Material sinks at the substrate
    heat_sinks_matter = jnp.zeros(tuple(s + 1 for s in shape), dtype='?')
    heat_sinks_matter = heat_sinks_matter.at[..., 0].set(True)

    # Index 0 in x and y are the mirror planes at the lens centre, so no sinks there
    heat_sinks_void = jnp.zeros_like(heat_sinks_matter)
    heat_sinks_void = heat_sinks_void.at[-1].set(True)
    heat_sinks_void = heat_sinks_void.at[:, -1].set(True)
    heat_sinks_void = heat_sinks_void.at[..., -1].set(True)

    return FEA3D_T(heat_sinks_matter), FEA3D_T(heat_sinks_void)


def heat_simulation(rho_p):
    """
    Heat simulation given a printed density. Material/void is seen as heat_eval sources. The heat_eval sinks are the
    points where the material/void should connect to.
    :param rho_p: Printed density including the side buffer [0, 1], one variant of printed.
    :return: (Heat of the material, Heat of the void, thermal conductivity of the material).
    """
    # Block average over resize_factor^3 voxels, cropped to a multiple of it (differentiable)
    f = ConfigSim.resize_factor
    n = [s // f for s in rho_p.shape]
    rho_p = rho_p[:n[0] * f, :n[1] * f, :n[2] * f].reshape(n[0], f, n[1], f, n[2], f).mean(axis=(1, 3, 5))

    fem_matter, fem_void = heat_fems(rho_p.shape)

    kappa_r_matter = f2param(rho_p, ConfigSim.kappa)
    src_matter = jnp.pad(rho_p, [(0, 1), (0, 1), (0, 1)], mode='constant', constant_values=0)
    T_matter = fem_matter.temperature(kappa_r_matter, src_matter)

    kappa_r_void = f2param(1 - rho_p, ConfigSim.kappa)
    src_void = jnp.pad(1 - rho_p, [(0, 1), (0, 1), (0, 1)], mode='constant', constant_values=0)
    T_void = fem_void.temperature(kappa_r_void, src_void)

    return jnp.sum(T_matter) / T_matter.size, jnp.sum(T_void) / T_void.size, kappa_r_matter




if __name__ == "__main__":
    import numpy as np
    import matplotlib.pyplot as plt
    rho = np.random.rand(100, 100, 100)
    sim = make_sim_tidy(rho)
    sim.plot_eps(z=0)
    plt.show()

    from tidy3d import web
    job = web.Job(simulation=sim, task_name="test")
    print(web.estimate_cost(job.task_id))


