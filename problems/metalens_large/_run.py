import h5py
import jax
import jax.numpy as jnp
import numpy as np
import tidy3d.web as web

from filtering._filter_loader import filter_loader
from filtering.dose_model.utils_dose_sim import calc_psf_GT
from global_config import ConfigG
from optimizer.optimizer import optimizer_nlopt
from plotter._plot_loader import plot_loader
from problems.metalens.simulation.simulation import printed
from problems.metalens_large.simulation._objective_loader import objective_loader
from problems.metalens_large.simulation.config_structure import ConfigSim
from problems.metalens_large.simulation.objective import reference_overlap, delete_tasks, clear_tmp, TMP_DIR
from problems.metalens_large.simulation.simulation import heat_simulation, make_sim_tidy
from projection._projection_loader import projection_loader


def run(resolution, betas, setting: dict, loss_hist, em_loss_hist, opt, max_evals, load=None, eval=False, run_id=0):
    """
    Runs the optimization of the large metalens (tidy3d). The design variable is the quadrant x, y >= 0, index 0 is
    the lens centre.
    :param resolution: Resolution of the design variable [px/um], ideally 1 / ConfigSim.dl.
    :param betas: List of the binarization levels.
    :param setting: Selects which problem should be optimized.
    :param load: Load the design variable of a saved run.
    :param eval: Activate intermediate evaluation/plotting of rho.
    :return: Loss and EM loss history.
    """
    jax.config.update("jax_enable_x64", True)

    plotter_eval = plot_loader(setting["plotter_eval"])
    plotter_final = plot_loader(setting["plotter_final"])

    init_value = 0.45

    # Design variable, no material at the outer edges and in the top layer
    rho_shape = (round(ConfigSim.lens_size * resolution),) * 2 + (round(ConfigSim.lens_height * resolution),)
    rho_0 = np.full(rho_shape, init_value)
    mask = np.ones(rho_shape)
    mask[-round(ConfigSim.buffer_side * resolution):] = 0
    mask[:, -round(ConfigSim.buffer_side * resolution):] = 0
    mask[..., -round(ConfigSim.buffer_top * resolution):] = 0

    if load is not None:
        with h5py.File(load) as f:
            rho_0 = f["lens_large"]["rho_design"][:]

    # The filter does not depend on beta, the PSF of the dlw dose filter is only calculated once
    filter_values = setting["filter_factor"] * resolution
    psf_GT = calc_psf_GT(filter_values) if setting["filters"].startswith("dose_conv") else None
    filter = filter_loader(setting["filters"], filter_values, setting["lp_deviation"], psf_GT)

    # Design filter before the lattice projection: no isolated exposures, contiguous written regions
    pad = round(setting.get("design_filter_radius", 0) * resolution)
    design_filter = filter_loader("conic_jax", pad) if pad > 0 else None

    def smooth(x):
        """
        Conic design filter with mirrored padding on all sides: the mirror planes (x = 0, y = 0) and the substrate
        are not treated as void. The mask is applied again, so the buffer regions stay empty.
        :param x: Design variable [nx, ny, nz].
        :return: Smoothed design variable [nx, ny, nz].
        """
        if design_filter is None:
            return x
        x = jnp.pad(x, pad, mode="symmetric")
        return design_filter(x)[pad:-pad, pad:-pad, pad:-pad] * mask

    def projections(beta):
        lattice = projection_loader(setting["init_projection"], setting["init_projection_values"], beta, resolution)
        return (lambda x: lattice(smooth(x)),
                projection_loader(setting["projection"], setting["projection_values"], beta, resolution))

    # Reference values: the ideal lens for the EM part, the printed starting structure for the heat part
    I_ref = reference_overlap()
    init_projection, projection = projections(betas[0])
    rho_start = printed(np.full(rho_shape, 1.) * mask, init_projection, filter, projection)
    T_mat, _, _ = heat_simulation(rho_start[len(rho_start) // 2])
    rho_start = printed(np.zeros(rho_shape) * mask, init_projection, filter, projection)
    _, T_void, _ = heat_simulation(rho_start[len(rho_start) // 2])
    init_val_mat = (T_mat + 1e-3) / (1 + setting["target_material"])  # Small offset to avoid singularities
    init_val_void = (T_void + 1e-3) / (1 + setting["target_void"])

    # Main optimization loop
    for beta in betas:
        print(f"beta: {beta}")
        # Recomputed in the backward pass instead of storing all intermediates, saves >10 GB VRAM for the large lens
        init_projection, projection = map(jax.checkpoint, projections(beta))
        objective = objective_loader(setting["objectives"], init_projection, filter, projection, I_ref,
                                     init_val_mat, init_val_void)
        def plotter_written(x, rho_printed, rho_nominal, projection, i):
            """
            Top row: written pattern, bottom row: written pattern after the dose filter (3 variants, not projected),
            3D plots: dose filtered pattern of the nominal laser power.
            """
            rho_written = init_projection(x)
            rho_filtered = filter(rho_written)
            plotter_eval(rho_written, rho_filtered, rho_filtered[len(rho_filtered) // 2], lambda r: r, i)

        rho_0, loss, em_loss, grads = optimizer_nlopt(rho_0, objective, mask, filter, projection, init_projection,
                                                      plotter_written, max_evals, eval=eval,
                                                      after_iteration=delete_tasks)  # Tasks are deleted on the server
        loss_hist += loss
        em_loss_hist += em_loss

        # Saving, same order as in the optimizer. Only the nominal printed variant is kept.
        rho_written = init_projection(rho_0 * mask)
        rho_printed = printed(rho_written, lambda x: x, filter, projection)
        sim_data = web.run(make_sim_tidy(np.asarray(rho_printed[len(rho_printed) // 2])),
                           task_name=f"final_{run_id}_{beta}", folder_name=ConfigSim.folder_name,
                           path=f"{TMP_DIR}/final.hdf5", verbose=False)
        plotter_final(sim_data, I_ref, loss_hist=loss_hist, em_loss_hist=em_loss_hist, beta=beta, run_id=run_id)
        clear_tmp()
        with h5py.File(f"{ConfigG.PATH}data_{run_id}_{beta}.h5", "w") as f:
            grp = f.create_group("lens_large")
            data = {"rho_design": rho_0, "rho_written": rho_written, "rho_printed": rho_printed[len(rho_printed) // 2],
                    "loss": loss_hist, "em_loss": em_loss_hist}
            for name, values in data.items():
                grp.create_dataset(name, data=np.asarray(values, dtype=np.float32), compression="gzip")

    return loss_hist, em_loss_hist
