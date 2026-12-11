"""
Plots the full structure of a small metalens result (problems/metalens/_run.py): density (design variable), writing
pattern, accumulated dose (nominal laser power) and final design, each as an x-z cross section through the centre of
the whole simulation domain (mirrored lens, substrate below, air above). Saved next to the h5 file.

Usage: python -m evaluate.new_evals.plot_designs path/to/data_0_inf.h5
"""
import sys

import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from cmcrameri import cm
from filtering._filter_loader import filter_loader
from filtering.dose_model.config_print import ConfigPrint
from filtering.dose_model.utils_dose_sim import calc_psf_GT
from problems.metalens.simulation.config_structure import ConfigSim
from projection._projection_loader import projection_loader
from utility.helper import f2param, split_int

jax.config.update("jax_enable_x64", True)

PLOT_FIELD = True  # Solves the EM problem of the final design (jaxwell) and plots |E|
PLOT_HEAT = True  # Solves the heat problems of the printed structure (tofea) and plots the temperatures
LOAD = True  # Loads saved results of the solves (<file>_solved.h5) instead of solving again, if they exist
three_d = True
CROP_3D = None  # Half width [um] of the region around the lens centre shown in 3D (e.g. 10 for the large lens), None = all
SUBSTRATE_3D = 5.  # Thickness [um] of the substrate block under the lens in 3D, 0 = no substrate

# path = sys.argv[1]
path = "/scratch/local/okuster/data/dlw_metalens/plots_lp_robust_final/data_0_inf.h5"
path_solved = path.replace(".h5", "_solved.h5")  # Results of the EM and heat solves
with h5py.File(path, "r") as f:
    large = "lens_large" in f  # Large tidy3d lens (only the 3D plot), otherwise the small FDFD lens
    if not large:
        grp = f["lens_3d"]
        density = grp["rho_design"][:]  # Quadrant, the lens centre is at the end
        written = grp["rho"][:]  # Writing pattern (after the initial projection), quadrant
        final = (grp["eps_normal"][:] - ConfigSim.epsilon[0]) / (ConfigSim.epsilon[1] - ConfigSim.epsilon[0])

if large:
    from problems.metalens_large.simulation.config_structure import ConfigSim as ConfigLarge
    resolution = round(1 / ConfigLarge.dl)
else:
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


if not large:
    # The final design is saved for the whole simulation domain, its design region is cut out like build_eps placed it
    shape = lens(density).shape
    x0, y0 = (split_int(final.shape[i] - shape[i])[0] for i in range(2))
    z0 = int(np.ceil((ConfigSim.buffer_bottom + ConfigSim.dpml) * resolution))
    # final = np.where(lens(dose)>0.5, 1., 0.)
    final = final[x0:x0 + shape[0], y0:y0 + shape[1], z0:z0 + shape[2]]

if not three_d and large:
    print("The 2D plots are only implemented for the small lens")
elif not three_d:
    for name, data in (("density", lens(density)), ("writing_pattern", np.round(lens(written))), ("dose", lens(dose)),
                       ("final_design", final)):
        # y-z slice through the lens centre. The scan lines run along x, so every x slice contains the written points.
        plane = data[data.shape[0] // 2]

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


    def save_image(plane, name, cmap, norm, outline):
        """
        Saves a slice like the plots above (no axes, frames or colorbar) with the outline of the design as a white line.
        :param plane: Values in the slice [n1, n2].
        :param name: Appended to the file name.
        :param norm: Colour normalisation.
        :param outline: Density in the same slice, its 0.5 contour is drawn.
        """
        fig = plt.figure(figsize=(8, 8 * plane.shape[1] / plane.shape[0]))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(plane.T, origin="lower", cmap=cmap, norm=norm, interpolation="nearest", aspect="auto")
        ax.contour(outline.T, levels=[0.5], colors="white", linewidths=0.8, origin="lower",
                   extent=(-0.5, plane.shape[0] - 0.5, -0.5, plane.shape[1] - 0.5))
        ax.axis("off")
        fig.savefig(path.replace(".h5", f"_{name}.png"), dpi=300)
        plt.close(fig)


    def solved(name, solve):
        """
        Result of a solve: loaded from path_solved if LOAD is set and it was saved before, otherwise solved and saved there.
        :param name: Name of the dataset in path_solved.
        :param solve: Function without arguments that computes the result.
        :return: Result as a numpy array.
        """
        with h5py.File(path_solved, "a") as f:
            if LOAD and name in f:
                print(f"{name}: loaded from {path_solved}")
                return f[name][:]
        result = np.asarray(solve())
        with h5py.File(path_solved, "a") as f:
            if name in f:
                del f[name]
            f.create_dataset(name, data=result, compression="gzip")
        print(f"{name}: solved and saved to {path_solved}")
        return result


    if PLOT_FIELD:
        with h5py.File(path, "r") as f:
            eps = f["lens_3d"]["eps_normal"][:]  # Whole simulation domain


        def solve_field():
            """|E| of the final design in the whole domain, same plane wave source as in problems/metalens/_run.py."""
            from problems.metalens.simulation.simulation import solve_em
            currents = jnp.ones((ConfigSim.currents_shape[0] * resolution, ConfigSim.currents_shape[1] * resolution, 1),
                                jnp.complex128)
            return np.linalg.norm(np.abs(np.stack(solve_em(jnp.asarray(eps), currents, resolution))), axis=0)


        E = solved("field", solve_field)

        pml = int(ConfigSim.dpml * resolution)
        plane = E[E.shape[0] // 2, pml:-pml, pml:-pml]  # Slice through the lens centre, whole domain without the PML
        outline = (eps[eps.shape[0] // 2, pml:-pml, pml:-pml] - ConfigSim.epsilon[0]) / (
                ConfigSim.epsilon[1] - ConfigSim.epsilon[0])
        print(f"field: max |E| {plane.max():.3g}")
        save_image(plane, "field", "RdBu", plt.Normalize(0, plane.max()), outline)

    if PLOT_HEAT:
        # Printed structure of the quadrant like in the optimization (nominal laser power), beta from data_{id}_{beta}.h5
        beta = float(path.rsplit("_", 1)[-1].removesuffix(".h5"))
        printed = np.asarray(projection_loader("ssp_jax", ConfigPrint.rho_th_GT, beta, resolution)(dose))

        # Same sinks as heat_simulation of the small lens: material at the substrate, void at the sides and the top
        nodes = tuple(s + 1 for s in printed.shape)
        sinks_material = jnp.zeros(nodes, dtype=bool).at[..., 0].set(True)
        sinks_void = (jnp.zeros(nodes, dtype=bool).at[0].set(True).at[-1].set(True).at[:, 0].set(True)
                      .at[:, -1].set(True).at[..., -1].set(True))
        outline = lens(printed)


        def solve_heat(sinks, source):
            """Temperature of the quadrant (tofea), from the nodes to the cells."""
            from tofea.fea3d import FEA3D_T
            T = FEA3D_T(sinks).temperature(f2param(source, ConfigSim.kappa), jnp.pad(source, [(0, 1)] * 3))
            return np.asarray(T).reshape(nodes)[:-1, :-1, :-1]


        for name, sinks, source in (("material", sinks_material, printed), ("void", sinks_void, 1 - printed)):
            T = lens(solved(f"temperature_{name}", lambda: solve_heat(sinks, source)))  # Full lens
            plane = T[T.shape[0] // 2]  # Slice through the lens centre, same size as the design plots
            print(f"temperature {name}: mean {T.mean():.3g}, max {T.max():.3g}")
            norm = LogNorm(vmin=max(np.percentile(plane[plane > 0], 1), 1e-12), vmax=plane.max(), clip=True)
            save_image(plane, f"temperature_{name}", "inferno", norm, outline[outline.shape[0] // 2])


if three_d:
    import pyvista as pv

    def mirror(quadrant):
        """Full lens from a quadrant of the large lens, its lens centre is at index 0."""
        q = np.concatenate([np.flip(quadrant, axis=0), quadrant], axis=0)
        return np.concatenate([np.flip(q, axis=1), q], axis=1)


    # Final design and writing pattern of the full (mirrored) lens, both on the design region. Small lens: the centre
    # is at the end of the quadrant, behind the side buffer (lens() crops it like build_eps), its final design was cut
    # out of eps_normal above
    with h5py.File(path, "r") as f:
        if large:
            design = mirror(f["lens_large"]["rho_printed"][:])
            written = mirror(f["lens_large"]["rho_written"][:])
        else:
            design = final
            written = lens(f["lens_3d"]["rho"][:])

    if CROP_3D is not None:  # Only the region around the lens centre, the full large lens has ~10^8 voxels
        c, w = written.shape[0] // 2, round(CROP_3D * resolution)
        design, written = design[c - w:c + w, c - w:c + w], written[c - w:c + w, c - w:c + w]
    structure = written  # or design

    if large:
        # The substrate has the same refractive index as the lens, so both are drawn as one body: filled layers under
        # the structure, one common contour
        n_sub = round(SUBSTRATE_3D * resolution)
        structure = np.concatenate([np.ones(structure.shape[:2] + (n_sub,)), structure], axis=2)
    else:
        # Field (whole simulation domain) and structure on the same grid: the structure is placed into the domain like
        # build_eps did, with the substrate below it, and the PML is cut off from both
        with h5py.File(path_solved, "r") as f:
            field = f["field"][:]
        domain = np.zeros(field.shape)
        domain[x0:x0 + shape[0], y0:y0 + shape[1], z0:z0 + shape[2]] = structure
        domain[..., :z0] = 1  # Substrate
        crop = (slice(int(ConfigSim.dpml * resolution), -int(ConfigSim.dpml * resolution)),) * 3
        structure, field = domain[crop], field[crop]

    # Same style as evaluate/new_evals/small_metalens.py: structure as contour, field as volume
    p = pv.Plotter(off_screen=True)
    p.add_mesh(pv.wrap(structure).contour(), cmap="binary")
    if not large:  # The field is only saved for the small lens
        p.add_volume(pv.wrap(100 * np.clip(field, 7.5e-3, 100)), cmap="RdBu", show_scalar_bar=False)
    p.camera_position = "yz"
    # p.add_axes()
    p.remove_scalar_bar()
    p.camera.elevation = 20
    p.camera.azimuth = -135
    p.camera.zoom(1.3)
    p.show(screenshot=path.replace(".h5", "_field_3d.png"))
    p.close()
