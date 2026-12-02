import jax.numpy as jnp
import tidy3d as td
from tidy3d.plugins.autograd import rescale

from heat_solver.finite_volume import temperature
from problems.metalens_large.simulation.config_structure import ConfigSim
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
        fields=["Ex"],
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

    kappa_mat = f2param(rho_p**3, ConfigSim.kappa)
    kappa_void = f2param((1 - rho_p)**3, ConfigSim.kappa)
    T_mat = temperature(kappa_mat, rho_p, sinks=((False, False), (False, False), (True, False)))  # Substrate
    # Outer x/y faces and top, the mirror planes (index 0) are insulated
    T_void = temperature(kappa_void, 1 - rho_p,
                         sinks=((False, True), (False, True), (False, True)))
    return jnp.mean(T_mat), jnp.mean(T_void), kappa_mat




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


