import numpy as np

from main_0 import main
from settings._setting_loader import setting_loader


if __name__ == "__main__":
    setting = setting_loader("metalens_large", "dlw_robust")
    resolution = 10  # 1 / ConfigSim.dl, hatching (0.2 um) and slicing (0.3 um) are whole voxels
    betas = [8, 16, np.inf]

    loss_hist, em_loss_hist = main(resolution, betas, setting, [], [], opt="nlopt", max_evals=15, eval=False,
                                   run_id=0)
