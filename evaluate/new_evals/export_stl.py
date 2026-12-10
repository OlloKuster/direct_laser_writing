import h5py
import numpy as np
import pyvista as pv

# Converts the final design of a saved result into an STL of the full lens (in um), saved next to the h5 file
path = "/scratch/local/okuster/data/dlw_metalens/plots_large_metalens/plots_large_metalens/plots_large_metalens/data_0_inf.h5"
voxel = 0.1  # Voxel size [um]: 0.1 for the large lens, 1 / resolution of the run for the small lens
substrate = 5.  # Thickness of a substrate block under the lens [um], 0 exports only the lens

with h5py.File(path) as f:
    if "lens_large" in f:
        rho = f["lens_large"]["rho_printed"][:]  # Quadrant, the lens centre is at index 0
        rho = np.concatenate([np.flip(rho, axis=0), rho], axis=0)
        rho = np.concatenate([np.flip(rho, axis=1), rho], axis=1)
    else:
        rho = f["lens_3d"]["eps_normal"][:]  # Whole simulation domain of the small lens
        rho = (rho - rho.min()) / (rho.max() - rho.min())
        rho = rho[..., ~(rho > 0.5).all(axis=(0, 1))]  # Cuts off the substrate (layers that are material everywhere)

n_sub = round(substrate / voxel)
rho = np.concatenate([np.ones(rho.shape[:2] + (n_sub,)), rho], axis=2)  # Substrate below, same footprint as the lens

surface = pv.wrap(np.pad(rho, 1)).contour([0.5]).scale(voxel)  # The empty border closes the surface
surface = surface.translate((0, 0, -(n_sub + 1) * voxel))  # Substrate surface (bottom of the lens) at z = 0
surface.save(path.replace(".h5", ".stl"))
print(f"{surface.n_cells:,} triangles, size {np.ptp(surface.points, axis=0).round(2)} um")
