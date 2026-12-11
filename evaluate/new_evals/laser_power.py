import h5py
import numpy as np
import os
import matplotlib
import matplotlib.pyplot as plt
import pyvista as pv

resolution = 14

font = {'family': 'arial',
        'size': 14}

matplotlib.rc('font', **font)

# Sweep through the laser powers
path_lp = "/scratch/local/okuster/data/dlw_metalens/plots_lp_sweep/"


lps = np.linspace(1, 5, 33)

lps = np.concatenate(([0.001, 0.5, 0.75], lps))

inds_lp = np.linspace(0, len(lps)-1, len(lps))
em_loss_list_lp = []

for i in inds_lp:
        with h5py.File(path_lp + f"data_{int(i)}_inf.h5") as f:
                grp = f["lens_3d"]
                print(grp.keys())
                loss = grp["loss"][:]

                # eps = grp["eps"][:]
                # p = pv.Plotter()
                # p.add_mesh(pv.wrap(eps).contour(), cmap='binary')
                # p.show()

                em_loss_list_lp.append(np.max(loss[-20:]))

# Sweep through the feature sizes

path_feature_size = "/scratch/local/okuster/data/dlw_metalens/plots_feature_size_sweep/"

feature_size_factor = [1., 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
feature_sizes = np.array(feature_size_factor) / np.sqrt(3)

inds_fs = np.linspace(0, len(feature_size_factor)-1, len(feature_size_factor))
em_loss_list_fs = []

for i in inds_fs:
        with h5py.File(path_feature_size + f"data_{int(i)}_inf.h5") as f:
                grp = f["lens_3d"]
                print(grp.keys())
                loss = grp["loss"][:]

                # eps = grp["eps"][:]
                # p = pv.Plotter()
                # p.add_mesh(pv.wrap(eps).contour(), cmap='binary')
                # p.show()

                em_loss_list_fs.append(np.max(loss[-20:]))

print(em_loss_list_fs)

path_final = "/scratch/local/okuster/data/dlw_metalens/plots_lp_robust_final/data_0_inf.h5"
with h5py.File(path_final) as f:
        grp = f["lens_3d"]
        loss_final = grp["em_loss"][:]

fig, ax1 = plt.subplots(1, 1, figsize=(16, 8))
lns1 = ax1.plot(lps, em_loss_list_lp, '--o', color='black', label='Laser Power')
ax1.set_xlabel(r"Relative laser power$\,$", fontsize=16)
ax1.set_ylabel(r"Electromagnetic FoM", fontsize=16)
ax1.set_xlim(lps[0], lps[-1])
lns3 = [ax1.scatter(2, np.max(loss_final[:-15]), marker='x', color='red',
                    label='Structural integrity + robustness')]
ax2 = ax1.twiny()
lns2 = ax2.plot(feature_sizes, em_loss_list_fs, '--s', color='gray', label='Min. feature size')
ax2.set_xlabel(r"Min. feature size ($\mathrm{\mu}$m)", fontsize=16)
ax2.set_xlim(min(feature_sizes), max(feature_sizes))
ax1.legend(lns1 + lns2 + lns3, [l.get_label() for l in lns1 + lns2 + lns3], loc='lower right', fontsize=14)
plt.tight_layout()
plt.savefig("laser_power/laser_power_comparison.png", dpi=450)
plt.close()

print(np.max(em_loss_list_fs))
