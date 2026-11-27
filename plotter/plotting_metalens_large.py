import matplotlib.pyplot as plt
import numpy as np

from global_config import ConfigG
from problems.metalens_large.simulation.config_structure import ConfigSim


def _monitor_plane(sim_data):
    """
    :param sim_data: Simulation data containing the monitor plane.
    :return: (x, y, Ex on the monitor plane, ideal lens phase, weights of the cells inside the lens aperture).
    """
    Ex = sim_data["prop_field_monitor"].Ex.sel(f=ConfigSim.freq0).isel(z=0)  # Full plane, symmetry applied
    x, y = Ex.x.values, Ex.y.values
    k = 2 * np.pi / ConfigSim.wavelength
    dz = ConfigSim.z_focus - ConfigSim.z_prop_monitor
    phase = -k * (np.sqrt(x[:, None] ** 2 + y[None, :] ** 2 + dz ** 2) - dz)  # Ideal lens, same as in the objective
    aperture = (np.abs(x)[:, None] <= ConfigSim.lens_size) & (np.abs(y)[None, :] <= ConfigSim.lens_size)
    weights = np.gradient(x)[:, None] * np.gradient(y)[None, :] * aperture
    return x, y, Ex.values, phase, weights


def focal_line(E, x, y, weights, x_focal):
    """
    Propagates a field on the monitor plane to points along x in the focal plane with the Rayleigh-Sommerfeld integral
    (exp(-i omega t), as tidy3d).
    :param E: Field on the monitor plane.
    :param x_focal: x-coordinates in the focal plane [um].
    :return: Field along x_focal.
    """
    k = 2 * np.pi / ConfigSim.wavelength
    dz = ConfigSim.z_focus - ConfigSim.z_prop_monitor
    line = []
    for x0 in x_focal:
        R = np.sqrt((x[:, None] - x0) ** 2 + y[None, :] ** 2 + dz ** 2)
        line.append(np.sum(E * weights * dz / (2 * np.pi * R ** 2) * (1 / R - 1j * k) * np.exp(1j * k * R)))
    return np.array(line)


def metalens_large_final_plot():
    """
    Creates the plotting function for the final diagnostics of the large metalens.
    :return: Final plotter function.
    """
    def plotter(sim_data, I_ref, loss_hist=None, em_loss_hist=None, beta=None, run_id=0):
        """
        Plots the amplitude and the phase deviation from the ideal lens on the monitor plane, the focal line compared
        with the ideal lens and the loss history. eta = transmission * phase quality.
        :param sim_data: Simulation data of the (nominal) printed structure.
        :param I_ref: Squared overlap of the ideal lens, from reference_overlap.
        """
        x, y, Ex, phase, weights = _monitor_plane(sim_data)
        amp_inc = np.sqrt(I_ref) / np.sum(weights)  # Mean incident amplitude
        overlap = np.sum(Ex * np.exp(-1j * phase) * weights)

        eta = np.abs(overlap) ** 2 / I_ref
        transmission = np.sum(np.abs(Ex) * weights) ** 2 / I_ref
        dphi = np.angle(Ex * np.exp(-1j * (phase + np.angle(overlap))))  # Deviation from the ideal lens, no piston
        intensity = np.abs(Ex) ** 2 * weights
        wavefront_error = np.sqrt(np.sum(intensity * dphi ** 2) / np.sum(intensity)) / (2 * np.pi)

        # Focal line of the design and of the ideal lens up to the third zero, normalized to the ideal peak
        first_zero = ConfigSim.wavelength * (ConfigSim.z_focus - ConfigSim.z_prop_monitor) / (2 * ConfigSim.lens_size)
        x_focal = np.linspace(-3 * first_zero, 3 * first_zero, 121)
        line = np.abs(focal_line(Ex, x, y, weights, x_focal)) ** 2
        line_ideal = np.abs(focal_line(amp_inc * np.exp(1j * phase), x, y, weights, x_focal)) ** 2
        line, line_ideal = line / line_ideal.max(), line_ideal / line_ideal.max()

        fig, ax = plt.subplots(2, 2, figsize=(14, 11))
        extent = (x[0], x[-1], y[0], y[-1])
        im = ax[0, 0].imshow((np.abs(Ex) / amp_inc).T, origin='lower', extent=extent, cmap='magma')
        fig.colorbar(im, ax=ax[0, 0], label=r"$|E_x| / |E_\mathrm{inc}|$")
        dphi_lit = np.where(np.abs(Ex) > 0.1 * amp_inc, dphi / (2 * np.pi), np.nan)  # The phase is meaningless in the dark
        im = ax[0, 1].imshow(dphi_lit.T, origin='lower', extent=extent, cmap='twilight', vmin=-0.5, vmax=0.5)
        fig.colorbar(im, ax=ax[0, 1], label=r"$\Delta\varphi$ (waves)")
        for a in ax[0]:
            a.set_xlabel(r"x ($\mathrm{\mu}$m)")
            a.set_ylabel(r"y ($\mathrm{\mu}$m)")

        ax[1, 0].plot(x_focal, line_ideal, '--', color='gray', label='Ideal lens')
        ax[1, 0].plot(x_focal, line, color='black', label='Design')
        ax[1, 0].set_xlabel(r"x in the focal plane ($\mathrm{\mu}$m)")
        ax[1, 0].set_ylabel("Intensity / ideal peak")
        ax[1, 0].legend()

        if loss_hist is not None:
            ax[1, 1].plot(loss_hist, color='black', label='FoM')
            etas = np.asarray(em_loss_hist).T  # [V, iterations]
            names = ["eroded", "normal", "dilated"] if len(etas) == 3 else ["normal"]
            for name, eta_v in zip(names, etas):
                ax[1, 1].plot(eta_v, label=rf"$\eta$ {name}")
            ax[1, 1].set_xlabel("Iteration")
            ax[1, 1].legend()

        fig.suptitle(rf"$\eta$ = {eta:.3f} = transmission {transmission:.3f} $\times$ phase {eta / transmission:.3f}, "
                     f"wavefront error {wavefront_error:.3f} waves, focal peak {line.max():.3f} of the ideal lens")
        plt.tight_layout()
        plt.savefig(f"{ConfigG.PATH}diagnostics_{run_id}_{beta}.png")
        plt.close()

    return plotter
