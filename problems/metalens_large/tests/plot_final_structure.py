"""
Plots the full, final 3D structure of the large metalens from a saved result (data_{run_id}_{beta}.h5).

The optimization only stores the quadrant x, y >= 0 (index 0 is the lens centre), so it is mirrored at x = 0 and
y = 0 before plotting. The lens is ~200 um wide but only a few um high, so z is exaggerated by default.

Usage:
    python -m problems.metalens_large.tests.plot_final_structure path/to/data_0_inf.h5
    python -m problems.metalens_large.tests.plot_final_structure path/to/data_0_inf.h5 --dataset rho_written --downsample 1
    python -m problems.metalens_large.tests.plot_final_structure path/to/data_0_inf.h5 --screenshot lens.png
    python -m problems.metalens_large.tests.plot_final_structure path/to/data_0_inf.h5 --mode volume
    python -m problems.metalens_large.tests.plot_final_structure path/to/data_0_inf.h5 --mode pattern
"""
import argparse

import h5py
import numpy as np
import pyvista as pv

from problems.metalens_large.simulation.config_structure import ConfigSim


def load_quadrant(path, dataset="rho_printed"):
    """
    Loads one density of a saved large-lens result.
    :param path: Path to the h5 file written by problems/metalens_large/_run.py.
    :param dataset: "rho_printed" (printed nominal structure), "rho_written" (writing pattern) or "rho_design".
    :return: Density of the quadrant [nx, ny, nz].
    """
    with h5py.File(path, "r") as f:
        return np.asarray(f["lens_large"][dataset][:], dtype=np.float32)


def downsample(rho, factor):
    """
    Block average over factor^3 voxels (cropped to a multiple of it), keeps the plot manageable for the full lens.
    :param rho: Density [nx, ny, nz].
    :param factor: Block size, 1 keeps the full resolution.
    :return: Downsampled density.
    """
    if factor == 1:
        return rho
    n = [s // factor for s in rho.shape]
    rho = rho[:n[0] * factor, :n[1] * factor, :n[2] * factor]
    return rho.reshape(n[0], factor, n[1], factor, n[2], factor).mean(axis=(1, 3, 5))


def mirror(rho_quadrant):
    """
    Full lens from the quadrant, index 0 in x and y is the lens centre (mirror planes).
    :param rho_quadrant: Density of the quadrant [nx, ny, nz].
    :return: Density of the full lens [2 nx, 2 ny, nz].
    """
    rho = np.concatenate([np.flip(rho_quadrant, axis=0), rho_quadrant], axis=0)
    return np.concatenate([np.flip(rho, axis=1), rho], axis=1)


def scan_lines(written, voxel, z_scale, threshold=0.5):
    """
    Writing pattern (after the initial projection) as laser scan lines: consecutive written voxels along x (the scan
    direction) are merged into one line, so the plot shows the hatching and slicing lattice directly.
    :param written: Written pattern of the full lens at full resolution [nx, ny, nz].
    :param voxel: Edge length of a voxel [um].
    :param z_scale: Exaggeration of z.
    :param threshold: Exposure above which a voxel counts as written.
    :return: (Lines as PolyData with the height as point data, number of lines).
    """
    nx, ny, nz = written.shape
    padded = np.pad(written > threshold, ((1, 1), (0, 0), (0, 0)))
    change = np.diff(padded.astype(np.int8), axis=0).transpose(1, 2, 0)  # [ny, nz, nx + 1], rows in order
    j, k, i_start = np.nonzero(change == 1)  # First written voxel of a line
    _, _, i_end = np.nonzero(change == -1)  # Voxel after the last written one, same rows in the same order

    x_edge = -nx * voxel / 2
    y = -(ny - 1) * voxel / 2 + j * voxel
    z = (k + 0.5) * voxel * z_scale
    n = len(i_start)
    points = np.empty((2 * n, 3))
    points[0::2] = np.column_stack([x_edge + i_start * voxel, y, z])
    points[1::2] = np.column_stack([x_edge + i_end * voxel, y, z])
    cells = np.column_stack([np.full(n, 2), np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)]).ravel()

    lines = pv.PolyData(points, lines=cells)
    lines.point_data["z (um)"] = points[:, 2] / z_scale
    return lines, n


def plot_structure(rho, voxel, z_scale=10., threshold=0.5, screenshot=None, mode="surface"):
    """
    Plots the structure on top of the substrate, as its iso-surface, as a volume rendering of the density or as the
    scan lines of the writing pattern.
    :param rho: Density of the full lens [nx, ny, nz].
    :param voxel: Edge length of a voxel [um].
    :param z_scale: Exaggeration of z, the lens is much wider than high.
    :param threshold: Iso-value of the surface, 0.5 is the printing threshold (only for mode "surface").
    :param screenshot: If given, the plot is saved there instead of opened interactively.
    :param mode: "surface" (iso-surface), "volume" (volume rendering, void transparent, material opaque) or "pattern"
                 (scan lines of the written pattern, rho must be the written pattern at full resolution).
    """
    nx, ny, nz = rho.shape
    grid = pv.ImageData(dimensions=rho.shape, spacing=(voxel, voxel, voxel * z_scale),
                        origin=(-(nx - 1) * voxel / 2, -(ny - 1) * voxel / 2, voxel * z_scale / 2))  # Voxel centres,
    # lens centre at x = y = 0, substrate surface at z = 0
    grid.point_data["rho"] = rho.ravel(order="F")

    substrate = pv.Box(bounds=(-nx * voxel / 2, nx * voxel / 2, -ny * voxel / 2, ny * voxel / 2, -2 * z_scale * voxel, 0))

    p = pv.Plotter(off_screen=screenshot is not None)
    p.add_mesh(substrate, color="lightsteelblue", opacity=0.4)
    if mode == "pattern":
        lines, n = scan_lines(rho, voxel, z_scale, threshold)
        p.add_mesh(lines, scalars="z (um)", cmap="viridis", line_width=2)
        info = f"{n:,} scan lines, z scaled x{z_scale:g}"
    elif mode == "volume":
        # Opacity rises with the density: void is transparent, gray is faint, material is nearly opaque
        p.add_volume(grid, scalars="rho", cmap="viridis", clim=(0, 1), opacity=[0, 0.02, 0.15, 0.6, 0.9],
                     scalar_bar_args={"title": "Density"})
        info = f"volume rendering, z scaled x{z_scale:g}"
    else:
        surface = grid.contour([threshold], scalars="rho")
        p.add_mesh(surface, color="gold", smooth_shading=True, specular=0.3)
        info = f"{surface.n_cells:,} triangles, z scaled x{z_scale:g}"
    p.show_grid(xtitle="x (um)", ytitle="y (um)", ztitle=f"z (um x {z_scale:g})")
    p.camera.elevation = 30
    p.camera.azimuth = -45
    p.add_text(info, font_size=10)
    if screenshot is None:
        p.show()
    else:
        p.show(screenshot=screenshot)
        print(f"Saved to {screenshot}")
    p.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plots the full 3D structure of a saved large-lens result.")
    parser.add_argument("path", help="h5 file written by problems/metalens_large/_run.py")
    parser.add_argument("--dataset", default="rho_printed", choices=["rho_printed", "rho_written", "rho_design"])
    parser.add_argument("--downsample", type=int, default=2, help="Block size of the averaging, 1 = full resolution")
    parser.add_argument("--z-scale", type=float, default=10., help="Exaggeration of z")
    parser.add_argument("--mode", default="surface", choices=["surface", "volume", "pattern"],
                        help="Iso-surface at --threshold (default), volume rendering of the density or scan lines of "
                             "the writing pattern after the initial projection")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Iso-value of the surface (mode surface) or exposure of a written voxel (mode pattern)")
    parser.add_argument("--screenshot", default=None, help="Save to this file instead of opening a window")
    args = parser.parse_args()
    if args.mode == "pattern":  # The lattice lines need the written pattern at full resolution
        args.dataset, args.downsample = "rho_written", 1

    rho = mirror(downsample(load_quadrant(args.path, args.dataset), args.downsample))
    print(f"{args.dataset}: full lens {rho.shape}, material fraction {np.mean(rho > args.threshold):.3f}")
    plot_structure(rho, ConfigSim.dl * args.downsample, z_scale=args.z_scale, threshold=args.threshold,
                   screenshot=args.screenshot, mode=args.mode)
